"""Zero-overlap tissue support (LossVarifoldNormBoundary_Partial.densityWeight) and honest optimizer stop reasons.

Run from the repository root:

    python -m unittest discover -s unittests -p 'test_zero_overlap*.py'
"""
import contextlib
import io
import math
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.optim.optimizer as _optimizer

if not hasattr(_optimizer, "_to_scalar"):  # torch < 2.8 (branch fix/torch-to-scalar-fallback)
    _optimizer._to_scalar = lambda x: x.squeeze() if isinstance(x, torch.Tensor) and x.dim() != 0 else x

import xmodmap  # noqa: E402
from xmodmap.distance import LossVarifoldNormBoundary_Partial  # noqa: E402
from xmodmap.model import CrossModalityBoundary  # noqa: E402
from xmodmap.model.Model import Model  # noqa: E402


def quiet():
    return contextlib.redirect_stdout(io.StringIO())


def grid(n, h, shift=(0.0, 0.0)):
    g = torch.arange(n, dtype=torch.float32) * h
    yy, xx = torch.meshgrid(g, g, indexing="ij")
    return torch.stack([xx.ravel() + shift[0], yy.ravel() + shift[1]], 1).to(torch.empty(0).device)


class Problem:
    """2-D two-class blocks in the unit box; the target is a 6x6 block, the source a 10x10 block."""

    def __init__(self, source_shift=(0.0, 0.0)):
        self.T = grid(6, 0.05)
        self.S = grid(10, 0.05, (-0.1 + source_shift[0], -0.1 + source_shift[1]))
        dev = self.T.device
        self.w_T = torch.full((len(self.T), 1), 0.0025, device=dev)
        self.w_S = torch.full((len(self.S), 1), 0.0025, device=dev)
        self.zeta_T = torch.stack([self.T[:, 0] < 0.12, self.T[:, 0] >= 0.12], 1).float()
        self.zeta_S = torch.stack([self.S[:, 0] < 0.12, self.S[:, 0] >= 0.12], 1).float()
        self.sigma = [0.2, 0.1]
        self.lamb = torch.tensor(0.4, device=dev)
        with quiet():
            self.loss = LossVarifoldNormBoundary_Partial(self.sigma, self.w_T, self.zeta_T, self.T, 0.025)
            self.loss.normalize_across_scale(grid(10, 0.05, (-0.1, -0.1)), self.w_S, self.zeta_S, torch.eye(2),
                                             self.lamb)
        self.pi = torch.eye(2, device=dev)


class TestDensityWeight(unittest.TestCase):

    def test_overlapping_source_is_bitwise_the_original_expression(self):
        p = Problem()
        qx = p.S.clone().requires_grad_(True)
        w = p.loss.densityWeight(qx)
        raw = p.loss.Kd(qx, p.T, torch.ones((qx.shape[0], 1)), p.w_T)
        reference = (raw - torch.min(raw)) / (torch.max(raw) - torch.min(raw))
        self.assertTrue(torch.equal(w, reference))
        g = torch.autograd.grad(w.sum(), qx)[0]
        qx2 = p.S.clone().requires_grad_(True)
        raw2 = p.loss.Kd(qx2, p.T, torch.ones((qx2.shape[0], 1)), p.w_T)
        g_ref = torch.autograd.grad(((raw2 - torch.min(raw2)) / (torch.max(raw2) - torch.min(raw2))).sum(), qx2)[0]
        self.assertTrue(torch.equal(g, g_ref))

    def test_zero_overlap_gives_zero_weights_and_the_target_self_loss(self):
        p = Problem(source_shift=(5.0, 5.0))           # every source particle far beyond the support kernel
        qx = p.S.clone().requires_grad_(True)
        qw = p.w_S.clone().requires_grad_(True)
        w = p.loss.densityWeight(qx)
        self.assertTrue(torch.equal(w, torch.zeros_like(w)))
        with quiet():
            value = p.loss(qx, qw, p.zeta_S, p.pi, p.lamb)
        self.assertTrue(math.isfinite(float(value)))
        self.assertAlmostEqual(float(value), 0.5 * float(p.loss.cst), delta=1e-6 * float(p.loss.cst))
        gx, gw = torch.autograd.grad(value, (qx, qw))
        self.assertTrue(bool(torch.isfinite(gx).all()) and bool(torch.isfinite(gw).all()))

    def test_equal_positive_density_gives_unit_weights(self):
        p = Problem()
        one = p.T[[14]].clone()                          # a single source particle: min == max > 0
        w = p.loss.densityWeight(one)
        self.assertTrue(torch.equal(w, torch.ones_like(w)))


class TestStopReasons(unittest.TestCase):

    @staticmethod
    def model_with(reports, losses):
        model = Model()
        model.steps, model.current_step = 100, len(losses) - 1
        model.logs = {"full": [], "steps": [torch.tensor(v) for v in losses], "step_reports": reports}
        return model

    def test_equal_losses_after_a_rejected_step_are_not_called_a_minimum(self):
        for nonfinite, kind in ((0, "line_search_no_decrease"), (3, "line_search_nonfinite")):
            model = self.model_with([{"status": "no_progress", "nonfinite_trials": nonfinite, "evaluations": 5},
                                     {"status": "no_progress", "nonfinite_trials": 0, "evaluations": 5}], [2.0, 2.0])
            with quiet():
                self.assertEqual(model.stoppingCondition(), 1)
            self.assertEqual(model.stop_reason["kind"], kind)

    def test_equal_losses_after_an_accepted_step_are_convergence(self):
        model = self.model_with([{"status": "accepted"}, {"status": "accepted"}], [2.0, 2.0 * (1 + 1e-7)])
        with quiet():
            self.assertEqual(model.stoppingCondition(), 1)
        self.assertEqual(model.stop_reason["kind"], "loss_change_below_tolerance")


class TestFitFromZeroOverlap(unittest.TestCase):

    def test_fit_starting_with_no_overlap_stays_finite(self):
        """Before the fix the first closure was NaN (min-max 0/0), and Model.optimize then failed on the float inf."""
        p = Problem(source_shift=(2.0, 0.0))           # far beyond the support kernel: densities underflow to 0
        root_pi = torch.sqrt(torch.eye(2, device=p.S.device) + 1e-6)  # exact identity would make the KL log(0)
        H = xmodmap.deformation.Hamiltonian([0.2], p.S, cA=1.0, cS=10.0, cT=1.0, dimEff=2, single=False,
                                            transform="rigid")
        shooting = xmodmap.deformation.Shooting(H, nt=3)
        pi_loss = xmodmap.distance.PiRegularizationSystem(p.zeta_S, p.zeta_T, p.w_T)
        pi_loss.weight = 0.0
        lamb_loss = xmodmap.distance.SupportRestrictionReg(torch.tensor(0.4472135955))
        lamb_loss.weight = 0.0
        model = CrossModalityBoundary(H, shooting, p.loss, pi_loss, lamb_loss)
        Model.__init__(model)
        variables = {"qx": p.S.clone().requires_grad_(True), "qw": p.w_S.clone().requires_grad_(True),
                     "px": torch.zeros_like(p.S).requires_grad_(True), "pw": torch.zeros_like(p.w_S).requires_grad_(True),
                     "pi_ST": (root_pi / 1e4).clone().requires_grad_(True), "zeta_S": p.zeta_S, "lamb": p.lamb}
        with tempfile.TemporaryDirectory() as tmp, quiet():
            model.init(variables, ["px", "pw"], precond={"pw": 0.5 / p.w_S, "pi_ST": 1e4}, savedir=tmp)
            model.optimize(3)
        self.assertTrue(torch.equal(p.loss.densityWeight(p.S), torch.zeros((len(p.S), 1), device=p.S.device)))
        losses = [float(v) for v in model.logs["steps"]]
        self.assertTrue(all(math.isfinite(v) for v in losses), losses)
        self.assertTrue(all("status" in r for r in model.logs["step_reports"]))


if __name__ == "__main__":
    unittest.main()
