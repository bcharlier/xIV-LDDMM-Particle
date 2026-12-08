"""Varifold matching of a censored source measure, and a fixed censoring field.

A data term of the form

    D^2 = 1/2 | c . (phi . mu_S) - mu_T |^2_W ,     c(x) = prod_k c_k(x) in [0, 1],

where each censor c_k is a *fixed* function of position: it has no parameters and is never optimised. Source mass
where c = 0 is unobserved: it is neither matched nor penalised. This is the mechanism `LossVarifoldNormBoundary`
already uses for the target's support; here the censors are passed in explicitly, so a second term can combine the
same support with another observation mask (e.g. positive-only annotations) without the two being merged into one
object.

Normalisation
-------------
`LossVarifoldNorm.set_normalization` scales each kernel width so that the loss *at the initial source* equals
0.6 / sigma. That makes the scale of the term depend on the start: a start with a large initial mismatch gets a
small weight. `normalize_to_target` instead uses the target's own norm,

    beta_sigma = (0.6 / sigma) * 2 / |mu_T|^2_sigma ,

so the term equals sum_sigma 0.6 / sigma when the censored source does not overlap the target and carries no mass
(a complete miss), and 0 at a perfect match, whatever the start.
"""

import math

import torch

from xmodmap.distance.LossVarifoldNorm import LossVarifoldNorm


class SmoothedIndicatorField:
    """Fixed field: a Gaussian-smoothed indicator set, given as particle masses.

        A(x) = min( 1, sum_j exp(-|x - y_j|^2 / (2 sigma^2)) a_j / (2 pi sigma^2)^(d/2) )

    a_j (N x 1) is the d-volume of the set inside particle j's cell, in the units of `points` to the power d (e.g.
    annotated area in unit-box units when the points are in the unit box). For a set sampled on a regular grid this is
    the convolution of its indicator with the normalised Gaussian: A = 1 deep inside the set, 1/2 on a straight edge, 0
    far away. A depends on the set alone: mass outside the set (e.g. unannotated tissue) plays no part. The clip at 1
    only removes grid ripple. The field is fixed once built (no parameters).
    """

    def __init__(self, points, mass, sigma):
        if mass.shape != (points.shape[0], 1):
            raise ValueError(f"mass must be ({points.shape[0]}, 1), got {tuple(mass.shape)}")
        if bool((mass < 0).any()):
            raise ValueError("mass must be non-negative")
        self.points = points
        self.mass = mass
        self.sigma = sigma
        self.d = points.shape[1]
        self.K = LossVarifoldNorm.GaussLinKernelSingle(sigma, self.d, 1)
        self.normaliser = (2.0 * math.pi * float(sigma) ** 2) ** (self.d / 2.0)

    def get_params(self):
        return {"type": "SmoothedIndicatorField", "sigma": self.sigma}

    def __call__(self, qx):
        ones = torch.ones((qx.shape[0], 1), dtype=qx.dtype, device=qx.device)
        return torch.clamp(self.K(qx, self.points, ones, self.mass) / self.normaliser, max=1.0)


class LossVarifoldNormCensored(LossVarifoldNorm):
    """`LossVarifoldNorm` with the source weights multiplied by fixed censor fields.

    censors : sequence of callables qx (N x d) -> (N x 1) weights in [0, 1]. They must not have learnable parameters;
              their product censors the source (see the module docstring). With no censors (the default) `__call__`
              is LossVarifoldNorm's, i.e. the ordinary (uncensored) varifold distance, and `normalize_to_target`
              still gives it a start-independent scale.
    """

    def __init__(self, sigmaVar, w_T, zeta_T, Ttilde, censors=()):
        super().__init__(sigmaVar, w_T, zeta_T, Ttilde)
        self.censors = list(censors)
        self.normalization = "none"

    def get_params(self):
        params = super().get_params()
        params["normalization"] = self.normalization
        params["censors"] = [c.get_params() if hasattr(c, "get_params") else type(c).__name__ for c in self.censors]
        return params

    def censor_weight(self, qx):
        """Product of the censors at qx (N x 1); ones without censors."""
        c = torch.ones((qx.shape[0], 1), dtype=qx.dtype, device=qx.device)
        for censor in self.censors:
            c = c * censor(qx)
        return c

    def normalize_to_target(self):
        """beta_sigma = (0.6 / sigma) * 2 / |mu_T|^2_sigma: start-independent (see the module docstring)."""
        beta = []
        nu_T = self.w_T * self.zeta_T
        for sig in self.sigmaVar:
            K = self.GaussLinKernelSingle(sig, self.d, self.labs)
            target_norm = K(self.Ttilde, self.Ttilde, nu_T, nu_T).sum()
            if not bool(target_norm > 0):
                raise ValueError("target measure has zero norm; nothing to normalise to")
            beta.append((0.6 / sig) * 2.0 / target_norm)
        self.beta = beta
        self.normalization = "target"

    def normalize_across_scale(self, Stilde, w_S, zeta_S, pi_STinit):
        """The parent's normalisation (initial mismatch = 0.6 / sigma per scale), on the censored initial source."""
        self.set_normalization(Stilde, w_S * self.censor_weight(Stilde), zeta_S, pi_STinit)
        self.normalization = "initial"

    def __call__(self, sSx, sSw, zeta_S, pi_ST):
        if not self.censors:
            return super().__call__(sSx, sSw, zeta_S, pi_ST)
        return super().__call__(sSx, sSw * self.censor_weight(sSx), zeta_S, pi_ST)
