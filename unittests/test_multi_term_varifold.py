"""Extra image-varifold terms: LossVarifoldNormCensored, SmoothedIndicatorField and CrossModalityBoundaryMultiTerm.

Run from the repository root:

    python -m unittest discover -s unittests -p 'test_multi_term*.py'

(pytest also collects it.)
"""
import contextlib
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.optim.optimizer as _optimizer

# torch < 2.8 lacks the private helper that xmodmap.optimizer.sLBFGS imports (branch fix/torch-to-scalar-fallback).
if not hasattr(_optimizer, "_to_scalar"):
    _optimizer._to_scalar = lambda x: x.squeeze() if isinstance(x, torch.Tensor) and x.dim() != 0 else x

import xmodmap  # noqa: E402
from xmodmap.distance import LossVarifoldNorm, LossVarifoldNormCensored, SmoothedIndicatorField  # noqa: E402
from xmodmap.model import CrossModalityBoundary, CrossModalityBoundaryMultiTerm, VarifoldTerm  # noqa: E402
from xmodmap.model.Model import Model  # noqa: E402

F64 = torch.float64
CSQPI = 1e4  # pi_ST preconditioning, as in the cross-modality examples
STEPS = 8


def quiet():
    return contextlib.redirect_stdout(io.StringIO())


@contextlib.contextmanager
def default_double():
    """xmodmap makes float32 the default tensor type; some of its losses allocate with the default dtype."""
    old = torch.empty(0).type()
    torch.set_default_tensor_type(torch.cuda.DoubleTensor if torch.cuda.is_available() else torch.DoubleTensor)
    try:
        yield
    finally:
        torch.set_default_tensor_type(old)


def base_model(*components):
    model = CrossModalityBoundary(*components)
    if "logs" not in vars(model):  # CrossModalityBoundary.__init__ skips Model.__init__ (branch fix/boundary-model-init)
        Model.__init__(model)
    return model


class Gyri:
    """Toy atlas plane in the unit box: three identical horizontal gray bands (STG, MTG, ITG from top to bottom) in
    white matter, on a regular grid of spacing H. The section is a window around the MTG band; the default
    annotation marks only the left half of the MTG band (positive-only, incomplete). Gray/white cannot tell the
    bands apart; the MTG channel can."""

    H = 0.05
    CENTERS = {"STG": 0.55, "MTG": 0.0, "ITG": -0.55}
    HALF = 0.15

    def __init__(self, dtype=torch.float32, shift=(0.0, 0.0), annotate=lambda x, y: x <= 0.0, nt=3):
        dev = torch.empty(0).device
        g = torch.arange(-21, 22, dtype=F64) * self.H
        yy, xx = torch.meshgrid(g, g, indexing="ij")
        S = torch.stack([xx.ravel(), yy.ravel()], 1)
        gray = torch.zeros(len(S), dtype=torch.bool)
        for c in self.CENTERS.values():
            gray |= (S[:, 1] - c).abs() <= self.HALF + 1e-9
        area = self.H ** 2
        nu_S = torch.stack([gray, ~gray], 1).to(F64) * area
        mtg = (S[:, 1].abs() <= self.HALF + 1e-9)
        window = (S[:, 0].abs() <= 0.4 + 1e-9) & (S[:, 1].abs() <= 0.3 + 1e-9)
        T, nu_T = S[window] + torch.tensor(shift, dtype=F64), nu_S[window]
        annotated = mtg[window] & annotate(S[window, 0], S[window, 1])
        to = lambda x: x.to(device=dev, dtype=dtype)
        self.dtype, self.nt = dtype, nt
        self.S, self.T = to(S), to(T)
        self.w_S, self.zeta_S = to(nu_S.sum(1, keepdim=True)), to(nu_S / nu_S.sum(1, keepdim=True))
        self.w_T, self.zeta_T = to(nu_T.sum(1, keepdim=True)), to(nu_T / nu_T.sum(1, keepdim=True))
        self.zeta_A = to(mtg[:, None].to(F64))       # fraction of each source particle's mass in the MTG channel
        self.annot = to(annotated[:, None].to(F64) * area)
        self.sigma = [0.4, 0.2, 0.1]
        self.dens = 0.05
        self.lamb = torch.tensor(0.4, dtype=dtype, device=dev)
        with quiet():
            self.data_loss = xmodmap.distance.LossVarifoldNormBoundary_Partial(self.sigma, self.w_T, self.zeta_T,
                                                                               self.T, self.dens)
            self.pi_loss = xmodmap.distance.PiRegularizationSystem(self.zeta_S, self.zeta_T, self.w_T)
            self.pi_loss.weight = 0.1 * 0.1 / math.log(2)
            self.pi0 = self.pi_loss.Pi_ST_init(self.w_S)
            self.data_loss.normalize_across_scale(self.S, self.w_S, self.zeta_S, self.pi0, self.lamb)
        self.lamb_loss = xmodmap.distance.SupportRestrictionReg(torch.tensor(0.4472135955, dtype=dtype, device=dev))
        self.lamb_loss.weight = 0.1

    def anatomical_loss(self, annot=None, censored=True):
        annot = self.annot if annot is None else annot
        censors = [SmoothedIndicatorField(self.T, annot, self.dens)] if censored else []
        loss = LossVarifoldNormCensored(self.sigma, annot, torch.ones_like(annot), self.T, censors=censors)
        with quiet():
            loss.normalize_to_target()
        return loss

    def term(self, weight, **kwargs):
        return VarifoldTerm("anatomical", self.anatomical_loss(**kwargs), self.zeta_A, weight=weight)

    def model(self, transform="rigid", terms=None, qx0=None):
        qx0 = self.S if qx0 is None else qx0
        H = xmodmap.deformation.Hamiltonian([0.4, 0.2], qx0, cA=1.0, cS=10.0, cT=1.0, dimEff=2, single=False,
                                            transform=transform)
        H.weight = 0.1
        shooting = xmodmap.deformation.Shooting(H, nt=self.nt)
        components = (H, shooting, self.data_loss, self.pi_loss, self.lamb_loss)
        if terms is None:
            return base_model(*components)
        return CrossModalityBoundaryMultiTerm(*components, terms)

    def variables(self, px=None, pi=None):
        pi = self.pi0 if pi is None else pi
        v = {"qx": self.S.clone().detach().requires_grad_(True), "qw": self.w_S.clone().detach().requires_grad_(True),
             "px": (torch.zeros_like(self.S) if px is None else px.clone()).requires_grad_(True),
             "pw": torch.zeros_like(self.w_S).requires_grad_(True),
             "pi_ST": (pi / CSQPI).clone().detach().requires_grad_(True), "zeta_S": self.zeta_S,
             "lamb": self.lamb}
        return v

    @staticmethod
    def preconditioned(v):
        return dict(v, pi_ST=v["pi_ST"] * CSQPI)

    def fit(self, model, steps, savedir, pi=None):
        """L-BFGS fit from zero momenta; with `pi` (square root of pi_ST) given, pi_ST is fixed to it."""
        to_optimize = ["px", "pw"] if pi is not None else ["px", "pw", "pi_ST"]
        with quiet():
            model.init(self.variables(pi=pi), to_optimize, precond={"pw": 0.5 / self.w_S, "pi_ST": CSQPI},
                       savedir=savedir)
            model.optimize(steps)
        opt = model.get_variables_optimized()
        end = model.shooting(opt["px"], opt["pw"], opt["qx"], opt["qw"])[-1][2].detach()
        return model, end

    def warm_up(self):
        """One loss + backward through the shooting at non-zero momenta (see the landmark tests: in float32 the first
        backward of a process can differ in the last bits from later ones)."""
        model = self.model()
        v = self.variables(px=torch.full_like(self.S, 1e-5))
        with quiet():
            sum(model.loss(**self.preconditioned(v))).backward()


# ---------------------------------------------------------------------------------------------------------------------
# The censoring field and the censored loss on their own
# ---------------------------------------------------------------------------------------------------------------------

class TestSmoothedIndicatorField(unittest.TestCase):

    def setUp(self):
        h = 0.05
        g = torch.arange(-30, 31, dtype=torch.float32) * h
        yy, xx = torch.meshgrid(g, g, indexing="ij")
        self.P = torch.stack([xx.ravel(), yy.ravel()], 1).to(torch.empty(0).device)
        self.inside = (self.P[:, 0] <= 0.0)[:, None]                       # half plane x <= 0
        self.mass = self.inside.to(self.P.dtype) * h * h
        self.field = SmoothedIndicatorField(self.P, self.mass, 0.1)

    def probe(self, x, y):
        return float(self.field(torch.tensor([[x, y]], dtype=self.P.dtype, device=self.P.device)))

    def test_one_inside_half_on_edge_zero_outside(self):
        self.assertAlmostEqual(self.probe(-0.8, 0.0), 1.0, delta=0.02)
        self.assertAlmostEqual(self.probe(0.025, 0.0), 0.5, delta=0.03)   # edge halfway between grid columns
        self.assertLess(self.probe(0.6, 0.0), 1e-6)
        self.assertEqual(self.probe(50.0, 50.0), 0.0)                     # far away: finite, exactly 0

    def test_values_in_unit_interval(self):
        values = self.field(self.P)
        self.assertTrue(bool(((values >= 0) & (values <= 1)).all()))

    def test_rejects_bad_mass(self):
        with self.assertRaises(ValueError):
            SmoothedIndicatorField(self.P, -self.mass, 0.1)
        with self.assertRaises(ValueError):
            SmoothedIndicatorField(self.P, self.mass[:-1], 0.1)


class TestLossVarifoldNormCensored(unittest.TestCase):

    def setUp(self):
        self.g = Gyri()

    def test_without_censors_is_the_plain_varifold_loss(self):
        g = self.g
        plain = LossVarifoldNorm(g.sigma, g.annot, torch.ones_like(g.annot), g.T)
        censored = LossVarifoldNormCensored(g.sigma, g.annot, torch.ones_like(g.annot), g.T)
        pi = torch.ones((1, 1), dtype=g.dtype, device=g.S.device)
        self.assertEqual(float(plain(g.S, g.w_S, g.zeta_A, pi)), float(censored(g.S, g.w_S, g.zeta_A, pi)))

    def test_source_mass_where_the_censor_is_zero_is_ignored(self):
        g = self.g
        loss = g.anatomical_loss()
        pi = torch.ones((1, 1), dtype=g.dtype, device=g.S.device)
        far = torch.tensor([[30.0, 30.0]], dtype=g.dtype, device=g.S.device)
        base = float(loss(g.S, g.w_S, g.zeta_A, pi))
        added = float(loss(torch.cat([g.S, far]), torch.cat([g.w_S, 100 * g.w_S[:1]]),
                           torch.cat([g.zeta_A, torch.ones_like(g.zeta_A[:1])]), pi))
        self.assertEqual(base, added)

    def test_target_normalisation_complete_miss_and_perfect_match(self):
        g = self.g
        loss = g.anatomical_loss()
        pi = torch.ones((1, 1), dtype=g.dtype, device=g.S.device)
        miss = float(loss(g.S + 30.0, g.w_S, g.zeta_A, pi))
        self.assertAlmostEqual(miss, sum(0.6 / s for s in g.sigma), delta=1e-4 * miss)
        exact = LossVarifoldNormCensored(g.sigma, g.annot, torch.ones_like(g.annot), g.T)
        exact.normalize_to_target()
        self.assertLess(abs(float(exact(g.T, g.annot, torch.ones_like(g.annot), pi))), 1e-4)
        self.assertEqual(loss.get_params()["normalization"], "target")

    def test_initial_normalisation_cannot_rank_starts(self):
        """The parent's normalisation sets every start's initial loss to sum 0.6/sigma: a correct and a wrong start
        look the same, which is why the anatomical term defaults to target normalisation."""
        values = {}
        for name, shift in (("correct", (0.0, 0.0)), ("on_STG", (0.0, 0.55))):
            g = Gyri(shift=shift)
            pi = torch.ones((1, 1), dtype=g.dtype, device=g.S.device)
            initial = LossVarifoldNormCensored(g.sigma, g.annot, torch.ones_like(g.annot), g.T,
                                               censors=[SmoothedIndicatorField(g.T, g.annot, g.dens)])
            with quiet():
                initial.normalize_across_scale(g.S, g.w_S, g.zeta_A, pi)
            values[name] = (float(initial(g.S, g.w_S, g.zeta_A, pi)), float(g.anatomical_loss()(g.S, g.w_S, g.zeta_A, pi)))
        total = sum(0.6 / s for s in Gyri().sigma)
        self.assertAlmostEqual(values["correct"][0], total, delta=1e-3 * total)
        self.assertAlmostEqual(values["on_STG"][0], total, delta=1e-3 * total)
        self.assertLess(values["correct"][1], 0.25 * values["on_STG"][1])


# ---------------------------------------------------------------------------------------------------------------------
# Positive-only anatomical supervision on the toy gyri
# ---------------------------------------------------------------------------------------------------------------------

class TestPositiveOnlyAnatomicalTerm(unittest.TestCase):

    @staticmethod
    def terms(g):
        pi = torch.ones((1, 1), dtype=g.dtype, device=g.S.device)
        with quiet():
            structural = float(g.data_loss(g.S, g.w_S, g.zeta_S, g.pi0, g.lamb))
        return structural, float(g.anatomical_loss()(g.S, g.w_S, g.zeta_A, pi))

    def test_correct_gyrus_beats_neighbouring_gyri(self):
        correct = self.terms(Gyri())
        for name, shift in (("STG", (0.0, 0.55)), ("ITG", (0.0, -0.55))):
            wrong = self.terms(Gyri(shift=shift))
            # gray/white cannot tell the bands apart ...
            self.assertLess(abs(wrong[0] - correct[0]), 0.05 * correct[0], name)
            # ... the MTG term can
            self.assertLess(correct[1], 0.25 * wrong[1], name)

    def test_unannotated_mtg_is_not_penalised(self):
        """Only the left half of the MTG band is annotated. Censored, the correct placement scores about as well as
        with a complete annotation; uncensored, the unannotated half of the atlas MTG counts as a mismatch."""
        half = Gyri()
        full = Gyri(annotate=lambda x, y: torch.ones_like(x, dtype=torch.bool))
        pi = torch.ones((1, 1), dtype=half.dtype, device=half.S.device)
        value = lambda g, **kw: float(g.anatomical_loss(**kw)(g.S, g.w_S, g.zeta_A, pi))
        censored_half, censored_full = value(half), value(full)
        uncensored_half = value(half, censored=False)
        self.assertLess(censored_half, 0.2 * uncensored_half)
        self.assertLess(censored_half, 2.0 * censored_full + 0.05)

    def test_unannotated_tissue_does_not_enter_the_anatomical_term(self):
        """Change everything about the unannotated target tissue (features and mass): the structural term changes,
        the anatomical term does not."""
        g = Gyri()
        model = g.model(terms=[g.term(1.0)])
        v = g.variables()
        with quiet():
            before = [float(t) for t in model.loss(**g.preconditioned(v))]
        unannotated = (g.annot[:, 0] == 0)
        g2 = Gyri()
        w_T = g2.w_T.clone()
        w_T[unannotated] *= 3.0
        zeta_T = g2.zeta_T.clone()
        zeta_T[unannotated] = zeta_T[unannotated].flip(-1)
        with quiet():
            g2.data_loss = xmodmap.distance.LossVarifoldNormBoundary_Partial(g2.sigma, w_T, zeta_T, g2.T, g2.dens)
            g2.data_loss.normalize_across_scale(g2.S, g2.w_S, g2.zeta_S, g2.pi0, g2.lamb)
        model2 = g2.model(terms=[g2.term(1.0)])
        with quiet():
            after = [float(t) for t in model2.loss(**g2.preconditioned(g2.variables()))]
        self.assertNotEqual(before[1], after[1])
        self.assertEqual(before[4], after[4])


# ---------------------------------------------------------------------------------------------------------------------
# The model: shared geometry, backward compatibility, gradients
# ---------------------------------------------------------------------------------------------------------------------

class TestMultiTermModel(unittest.TestCase):

    def test_no_terms_is_crossmodalityboundary(self):
        g = Gyri()
        v = g.variables(px=torch.full_like(g.S, 1e-5))
        with quiet():
            base = [float(t) for t in g.model().loss(**g.preconditioned(v))]
            multi = g.model(terms=[])
            values = [float(t) for t in multi.loss(**g.preconditioned(v))]
        self.assertEqual(base, values)
        self.assertEqual(multi.term_names, ["hamiltonian", "data", "pi", "lambda"])

    def test_weight_zero_term_adds_an_exact_zero_and_is_still_reported(self):
        g = Gyri()
        v = g.variables(px=torch.full_like(g.S, 1e-5))
        multi = g.model(terms=[g.term(0.0)])
        with quiet():
            base = [float(t) for t in g.model().loss(**g.preconditioned(v))]
            values = [float(t) for t in multi.loss(**g.preconditioned(v))]
        self.assertEqual(values[:4], base)
        self.assertEqual(values[4], 0.0)
        multi.variables, multi.precond = v, (lambda x: g.preconditioned(x))
        components = multi.components()
        self.assertGreater(components["anatomical"], 0.0)
        self.assertAlmostEqual(components["data"], base[1], delta=1e-6 * abs(base[1]))

    def test_fixed_identity_map_with_zero_pi_weight_is_finite(self):
        """A fixed identity pi (SingleModality's formulation): KL(pi) would be 0 * log 0 = NaN, so a zero-weight pi
        regulariser is not evaluated and contributes an exact 0."""
        g = Gyri()
        g.pi_loss.weight = 0.0
        eye = torch.eye(2, dtype=g.dtype, device=g.S.device)
        model = g.model(terms=[g.term(1.0)])
        v = dict(g.variables(px=torch.full_like(g.S, 1e-5), pi=eye * CSQPI), pi_ST=eye)   # the loss sees eye ** 2
        with quiet():
            losses = model.loss(**v)
        self.assertEqual(float(losses[2]), 0.0)
        self.assertTrue(all(math.isfinite(float(t)) for t in losses))
        with quiet():
            nan_kl = float(g.pi_loss(g.w_S, eye))
        self.assertTrue(math.isnan(nan_kl))      # why the zero-weight KL must be skipped, not multiplied by 0

    def test_rejects_clashing_names(self):
        g = Gyri()
        with self.assertRaises(ValueError):
            g.model(terms=[VarifoldTerm("data", g.anatomical_loss(), g.zeta_A)])
        with self.assertRaises(ValueError):
            g.model(terms=[g.term(1.0), g.term(1.0)])

    def test_weight_zero_fit_is_bitwise_the_base_fit(self):
        """Run in a fresh process (float32 GPU fits depend on process history; see the landmark tests)."""
        with tempfile.TemporaryDirectory(prefix="xmodmap_multiterm_") as tmp:
            done = subprocess.run([sys.executable, os.path.abspath(__file__), "--zero-weight-check", tmp],
                                  capture_output=True, text=True, timeout=1800)
        lines = [line for line in done.stdout.splitlines() if line.startswith("ZERO_WEIGHT ")]
        self.assertTrue(lines, done.stdout[-2000:] + done.stderr[-2000:])
        result = json.loads(lines[-1][len("ZERO_WEIGHT "):])
        self.assertEqual(result["columns"], [4, 5, 4])
        for key in ("weight0_logs_equal", "weight0_extra_zero", "weight0_end_equal", "noterm_logs_equal",
                    "noterm_end_equal"):
            self.assertTrue(result[key], result)

    def test_gradient_of_the_combined_objective_matches_finite_differences(self):
        """float64, rigid and similarity (affine) transforms: directional derivatives of the summed objective."""
        with default_double():
            torch.manual_seed(1)
            for transform, censored in (("rigid", True), ("affine", True), ("rigid", False), ("affine", False)):
                g = Gyri(dtype=F64, shift=(0.03, 0.12))
                model = g.model(transform, terms=[g.term(2.0, censored=censored)])
                v = g.variables(px=1e-4 * torch.randn_like(g.S))
                keys = ("px", "pw", "pi_ST")
                with quiet():
                    total = sum(model.loss(**g.preconditioned(v)))
                # pw is unused by the rigid flow (weights do not change): its gradient is 0
                grads = [torch.zeros_like(v[k]) if gk is None else gk for k, gk in
                         zip(keys, torch.autograd.grad(total, [v[k] for k in keys], allow_unused=True))]
                for _ in range(3):
                    direction = [torch.randn_like(v[k]) for k in keys]
                    direction[2] = direction[2] * 1e-4  # pi_ST is preconditioned by CSQPI
                    analytic = sum(float((gk * dk).sum()) for gk, dk in zip(grads, direction))
                    eps = 1e-6
                    values = []
                    for sign in (1.0, -1.0):  # the shooting differentiates H, so no torch.no_grad here
                        moved = dict(v, **{k: (v[k] + sign * eps * d).detach().requires_grad_(True)
                                           for k, d in zip(keys, direction)})
                        with quiet():
                            values.append(float(sum(model.loss(**g.preconditioned(moved)))))
                    numeric = (values[0] - values[1]) / (2 * eps)
                    self.assertAlmostEqual(analytic, numeric, delta=1e-5 * max(1.0, abs(numeric)), msg=transform)

    def test_terms_share_the_geometry_and_their_gradients_add(self):
        with default_double():
            g = Gyri(dtype=F64, shift=(0.0, 0.12))
            v = g.variables(px=torch.full_like(g.S, 1e-5))
            grads = {}
            for name, weight in (("both", 1.0), ("base", 0.0)):
                model = g.model(terms=[g.term(weight)])
                vv = dict(v, px=v["px"].detach().clone().requires_grad_(True))
                with quiet():
                    losses = model.loss(**g.preconditioned(vv))
                grads[name] = torch.autograd.grad(sum(losses), vv["px"])[0]
            model = g.model(terms=[g.term(1.0)])
            vv = dict(v, px=v["px"].detach().clone().requires_grad_(True))
            with quiet():
                losses = model.loss(**g.preconditioned(vv))
            anatomical = torch.autograd.grad(losses[4], vv["px"])[0]
            self.assertGreater(float(anatomical.norm()), 0.0)
            self.assertTrue(torch.allclose(grads["both"], grads["base"] + anatomical, rtol=1e-9, atol=1e-12))

    @staticmethod
    def fixed_pi_problem(shift):
        """Gyri with pi_ST fixed to (almost) gray->gray, white->white: a learned 2x2 pi can swap gray and white on this
        periodic toy. Returns the problem and the square root of pi_ST (not exactly the identity, whose zero entries
        make the KL term log(0))."""
        g = Gyri(shift=shift)
        root_pi = torch.sqrt(torch.eye(2, dtype=g.dtype, device=g.S.device) + 1e-6)
        with quiet():
            g.data_loss.normalize_across_scale(g.S, g.w_S, g.zeta_S, root_pi, g.lamb)
        return g, root_pi

    def test_anatomical_gradient_exists_only_where_atlas_mtg_overlaps_the_annotation(self):
        """Translate the atlas vertically by t; the annotated band sits at y = 0.4 (atlas MTG must move up 0.4).
        Censoring happens before kernel smoothing, so atlas MTG outside the annotation neither costs nor attracts:
        disjoint placements sit on a flat plateau at the complete-miss value sum 0.6/sigma; overlapping ones get a
        gradient towards the annotation."""
        g, _ = self.fixed_pi_problem((0.0, 0.4))
        loss = g.anatomical_loss()
        pi = torch.ones((1, 1), dtype=g.dtype, device=g.S.device)
        plateau = sum(0.6 / s for s in g.sigma)
        for t in (-0.3, -0.2, -0.15, 0.0, 0.1, 0.2, 0.3):
            shift = torch.tensor([0.0, t], dtype=g.dtype, device=g.S.device, requires_grad=True)
            value = loss(g.S + shift, g.w_S, g.zeta_A, pi)
            slope = float(torch.autograd.grad(value, shift)[0][1])
            if t <= -0.15:   # atlas MTG band [t - 0.15, t + 0.15] is >= 0.15 below the annotation [0.25, 0.55]
                self.assertAlmostEqual(float(value), plateau, delta=1e-4 * plateau, msg=t)
                self.assertLess(abs(slope), 1e-3, msg=t)
            else:
                self.assertLess(float(value), plateau, msg=t)
                self.assertLess(slope, 0.0, msg=t)  # moving up (towards the annotation) lowers the term

    def test_uncensored_term_keeps_a_gradient_where_the_censored_one_is_flat(self):
        """Without the annotation censor (ordinary varifold distance), atlas MTG disjoint from the annotation still
        interacts with it through the kernels: no plateau, and the slope points towards the annotation."""
        g, _ = self.fixed_pi_problem((0.0, 0.4))
        pi = torch.ones((1, 1), dtype=g.dtype, device=g.S.device)
        censored, uncensored = g.anatomical_loss(), g.anatomical_loss(censored=False)
        for t in (-0.3, -0.2, -0.15):   # disjoint: the censored term is flat here
            shift = torch.tensor([0.0, t], dtype=g.dtype, device=g.S.device, requires_grad=True)
            flat = torch.autograd.grad(censored(g.S + shift, g.w_S, g.zeta_A, pi), shift)[0][1]
            slope = torch.autograd.grad(uncensored(g.S + shift, g.w_S, g.zeta_A, pi), shift)[0][1]
            self.assertLess(abs(float(flat)), 1e-3, msg=t)
            self.assertLess(float(slope), -1e-2, msg=t)   # moving up, towards the annotation, lowers it

    def test_anatomical_term_moves_a_wrong_start_to_the_annotated_gyrus(self):
        """Start with the annotated band 0.3 above atlas MTG (0.25 below STG). Gray/white alone settles on STG; with
        the MTG term (weight 5) the rigid fit settles on MTG. (At weight 1 the line search jumps to ITG, a structural
        match on the anatomical plateau: the term does not make a local fit global.)"""
        g, root_pi = self.fixed_pi_problem((0.0, 0.3))
        with tempfile.TemporaryDirectory(prefix="xmodmap_multiterm_") as tmp:
            ends = {}
            for name, terms in (("structural", None), ("with_anatomical", [g.term(5.0)])):
                _, end = g.fit(g.model(terms=terms), 40, os.path.join(tmp, name), pi=root_pi)
                ends[name] = float((end - g.S).mean(0)[1])      # mean vertical displacement of the source
        # MTG must move up 0.3, STG down 0.25
        self.assertAlmostEqual(ends["structural"], -0.25, delta=0.05)
        self.assertAlmostEqual(ends["with_anatomical"], 0.3, delta=0.05)


def zero_weight_check(tmp):
    """Fits (float32, default device) of: the base model, the multi-term model with a weight-0 term, the multi-term
    model with no term. Prints one ZERO_WEIGHT json line."""
    g = Gyri()
    g.warm_up()
    base, base_end = g.fit(g.model(), STEPS, os.path.join(tmp, "base"))
    weight0, weight0_end = g.fit(g.model(terms=[g.term(0.0)]), STEPS, os.path.join(tmp, "weight0"))
    noterm, noterm_end = g.fit(g.model(terms=[]), STEPS, os.path.join(tmp, "noterm"))
    rows = lambda m: [[float(v) for v in row] for row in m.log]
    result = {
        "columns": [len(base.log[0]), len(weight0.log[0]), len(noterm.log[0])],
        "weight0_logs_equal": [r[:4] for r in rows(weight0)] == rows(base),
        "weight0_extra_zero": all(r[4] == 0.0 for r in rows(weight0)),
        "weight0_end_equal": bool(torch.equal(weight0_end, base_end)),
        "noterm_logs_equal": rows(noterm) == rows(base),
        "noterm_end_equal": bool(torch.equal(noterm_end, base_end)),
        "closures": len(base.log),
    }
    print("ZERO_WEIGHT " + json.dumps(result))


if __name__ == "__main__":
    if "--zero-weight-check" in sys.argv:
        zero_weight_check(sys.argv[sys.argv.index("--zero-weight-check") + 1])
    else:
        unittest.main()
