"""CrossModalityBoundary with extra image-varifold terms on the same deformed source.

    E = gamma H(p, q) + lambda_0 D^2_0(phi.S; pi_ST) + KL(pi_ST) + R(lambda) + sum_k lambda_k D^2_k(phi.S)

Every term is evaluated on the *same* shot source particles (qx1, qw1): one flow, one set of momenta, so the
geometric parameters are shared and the gradients of all terms add up in a single backward pass. Each extra term
(`VarifoldTerm`) carries its own fixed source features zeta_k (Ns x L_k: e.g. the fraction of each particle's mass that
is one anatomical channel), its own fixed feature map pi_k (not optimised) and its own data loss object (e.g.
`LossVarifoldNormCensored` with its own target measure and censors).

`loss` returns (hamiltonian, data, pi, lambda, *extra) in the order of `terms`; `term_names` names them. A term with
weight 0 contributes an exact 0 and is not evaluated; so does a pi regulariser with weight 0 (a fixed feature map, as in
SingleModality, where KL(pi) of an identity is 0 * log 0), so with every extra weight 0 the objective, its gradients and
the optimisation are those of CrossModalityBoundary. With no extra terms the 4-tuple is CrossModalityBoundary's.
"""

import numpy as np
import torch
from matplotlib import pyplot as plt

from xmodmap.model.CrossModalityBoundary import CrossModalityBoundary
from xmodmap.model.Model import Model


class VarifoldTerm:
    """One extra data term: `weight * loss(qx1, qw1, zeta_S, pi_ST)` on the shot source.

    name   : label used in logs and `term_names` (must not be one of the four base names)
    loss   : callable (qx, qw, zeta_S, pi_ST) -> scalar, e.g. `LossVarifoldNormCensored`
    zeta_S : (Ns x L) fixed source feature fractions; the term's source measure is qw1 * zeta_S
    pi_ST  : (L x F) fixed feature map, used as pi_ST ** 2 like the main term (default: identity, L == F required)
    weight : lambda_k
    """

    def __init__(self, name, loss, zeta_S, pi_ST=None, weight=1.0):
        if pi_ST is None:
            L, F = zeta_S.shape[-1], loss.zeta_T.shape[-1] if hasattr(loss, "zeta_T") else zeta_S.shape[-1]
            if L != F:
                raise ValueError(f"term {name!r}: pi_ST is required when source ({L}) and target ({F}) features differ")
            pi_ST = torch.eye(L, dtype=zeta_S.dtype, device=zeta_S.device)
        self.name = str(name)
        self.loss = loss
        self.zeta_S = zeta_S
        self.pi_ST = pi_ST
        self.weight = weight

    @property
    def active(self):
        return self.weight != 0

    def value(self, qx1, qw1):
        """Unweighted D^2 of this term at the shot source."""
        return self.loss(qx1, qw1, self.zeta_S, self.pi_ST)

    def get_params(self):
        loss_params = self.loss.get_params() if hasattr(self.loss, "get_params") else type(self.loss).__name__
        return {"name": self.name, "weight": self.weight, "loss": loss_params}


class CrossModalityBoundaryMultiTerm(CrossModalityBoundary):
    """CrossModalityBoundary plus `terms` (list of `VarifoldTerm`) evaluated on the same deformed source."""

    BASE_TERMS = ("hamiltonian", "data", "pi", "lambda")

    def __init__(self, hamiltonian, shooting, dataLoss, piLoss, lambLoss, terms=()):
        super().__init__(hamiltonian, shooting, dataLoss, piLoss, lambLoss)
        Model.__init__(self)  # per-instance logs (CrossModalityBoundary.__init__ does not call it)
        self.terms = list(terms)
        names = [t.name for t in self.terms]
        if len(set(names)) != len(names) or set(names) & set(self.BASE_TERMS):
            raise ValueError(f"extra term names must be unique and differ from {self.BASE_TERMS}: {names}")

    @property
    def term_names(self):
        return [*self.BASE_TERMS, *[t.name for t in self.terms]]

    def get_params(self):
        params = super().get_params()
        params["terms"] = [t.get_params() for t in self.terms]
        return params

    def _shoot(self, px, pw, qx, qw):
        _, _, qx1, qw1 = self.shooting(px, pw, qx, qw)[-1]
        return qx1, qw1

    def loss(self, px=None, pw=None, qx=None, qw=None, pi_ST=None, zeta_S=None, lamb=None):
        # Same operations, in the same order, as CrossModalityBoundary.loss (without its timing prints).
        hLoss = self.hamiltonian.weight * self.hamiltonian(px, pw, qx, qw)
        qx1, qw1 = self._shoot(px, pw, qx, qw)
        dLoss = self.dataLoss.weight * self.dataLoss(qx1, qw1, zeta_S, pi_ST, lamb)
        if self.piLoss.weight != 0:
            pLoss = self.piLoss.weight * self.piLoss(qw1, pi_ST)
        else:  # fixed feature map (e.g. identity, as in SingleModality): the KL is not evaluated -- for a
            # zero-entry pi it is 0 * log 0 = NaN, which a zero weight would not remove
            pLoss = torch.zeros((), dtype=hLoss.dtype, device=hLoss.device)
        lLoss = self.lambLoss.weight * self.lambLoss(lamb)
        extra = []
        for term in self.terms:
            if term.active:
                extra.append(term.weight * term.value(qx1, qw1))
            else:  # exact 0, outside the graph: weight 0 leaves the objective and its gradients unchanged
                extra.append(torch.zeros((), dtype=hLoss.dtype, device=hLoss.device))
        losses = (hLoss, dLoss, pLoss, lLoss, *extra)
        print("loss: " + str(sum(float(l.detach()) for l in losses)) + "; "
              + "; ".join(f"{name}: {float(l.detach()):.6g}" for name, l in zip(self.term_names, losses)))
        return losses

    def components(self, variables=None):
        """Unweighted data terms at `variables` (default: the current ones), without gradients.

        Returns {"data": D^2 of the main term, <term name>: D^2 of each extra term (evaluated even at weight 0)}.
        """
        variables = self.variables if variables is None else variables
        v = {k: (x.detach() if torch.is_tensor(x) else x) for k, x in self.precond(variables).items()}
        with torch.enable_grad():  # the shooting differentiates the Hamiltonian; detached copies keep `variables` clean
            state = [v[k].clone().requires_grad_(True) for k in ("px", "pw", "qx", "qw")]
            qx1, qw1 = (x.detach() for x in self._shoot(*state))
        with torch.no_grad():
            out = {"data": float(self.dataLoss(qx1, qw1, v["zeta_S"], v["pi_ST"], v["lamb"]))}
            for term in self.terms:
                out[term.name] = float(term.value(qx1, qw1))
        return out

    def check_resume(self, checkpoint):
        super().check_resume(checkpoint)
        assert [t.get_params() for t in self.terms] == checkpoint.get("terms")

    def print_log(self, logScale=False):
        names = self.term_names
        logs = np.asarray([[float(v) for v in entry] for entry in self.log])
        f, ax = plt.subplots()
        for k, name in enumerate(names):
            values = logs[:, k]
            ax.plot(np.log(values + 1.0) if logScale else values, label=f"{name} loss, Final = {values[-1]}")
        ax.legend()
        return f
