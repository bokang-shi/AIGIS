"""Bayesian adaptation of a source reporting law to an unlabelled cohort.

A group's unknown broad-profile proportion has a Beta prior. Each molecule
is evaluated using the posterior predictive proportion from the other
structures in its group. A singleton falls back to the prior exactly.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.special import roots_jacobi


@lru_cache(maxsize=64)
def _nodes(size, prior, concentration):
    # Jacobi weights are (1-x)^alpha (1+x)^beta on [-1,1].
    a = prior * concentration
    b = (1.0 - prior) * concentration
    x, w = roots_jacobi(size, b - 1.0, a - 1.0)
    return 0.5 * (x + 1.0), np.log(w / w.sum())


def _compute(scores, source, groups, center, concentration, nodes):
    theta, prior = _nodes(nodes, float(center), float(concentration))
    groups = np.asarray(groups)
    n = int(groups.max()) + 1
    bank = np.broadcast_to(prior, (n, len(prior))).copy()

    def evidence(s):
        active = s[:, None] * theta[None, :] / source
        other = (1.0 - s[:, None]) * (1.0 - theta[None, :]) / (1.0 - source)
        return np.log(active + other)

    for i in range(0, len(scores), 512):
        sl = slice(i, i + 512)
        np.add.at(bank, groups[sl], evidence(scores[sl]))
    values = np.empty(len(scores))
    for i in range(0, len(scores), 512):
        sl = slice(i, i + 512)
        # Removing one's own likelihood before integration prevents an
        # extreme molecule from changing the prior assigned to itself.
        log = bank[groups[sl]] - evidence(scores[sl])
        weight = np.exp(log - log.max(1, keepdims=True))
        values[sl] = (weight * theta[None, :]).sum(1) / weight.sum(1)
    return values


def leave_one_out(scores, source, groups, *, center=None, concentration=2.0):
    """Return one unlabelled cohort proportion per molecule using only peers.

    Given a calibrated source broad probability q, the ratio of structure
    densities for a group proportion z versus the source proportion p is
    q*z/p+(1-q)*(1-z)/(1-p). The product over all peers is a polynomial
    of degree group size minus one. For small groups a Gaussian quadrature
    rule is exact. Larger groups use convergence checks.
    """
    values = np.asarray(scores, dtype="d")
    p = float(source)
    prior = p if center is None else float(center)
    if not (0.0 < p < 1.0 and 0.0 < prior < 1.0 and concentration > 0.0):
        raise ValueError("Expected interior probabilities and positive prior mass")
    if (
        values.ndim != 1
        or np.shape(groups) != values.shape
        or not np.all((values >= 0.0) & (values <= 1.0))
    ):
        raise ValueError("Supply one group and a valid probability for each structure")
    if not len(values):
        return values.copy()
    _, groups = np.unique(groups, return_inverse=True)
    sizes = np.bincount(groups)
    out = np.full(len(values), prior)
    keep = sizes[groups] > 1
    if not keep.any():
        return out
    _, merged = np.unique(groups[keep], return_inverse=True)
    n = int(sizes.max())
    last = None
    m = min(64, (n + 2) // 2)
    while m <= 1024:
        predicted = _compute(values[keep], p, merged, prior, concentration, m)
        if 2 * m > n or (
            last is not None and np.max(np.abs(predicted - last)) < 1.0e-8
        ):
            out[keep] = predicted
            return out
        last = predicted
        m *= 2
    raise ArithmeticError("The group rate did not converge")


def ratio(model, scores, groups, *, center=None, concentration=2.0):
    """Return the source-calibrated odds correction for each input molecule."""
    from .profile_prevalence import _logit

    calibrated = model.transform(scores)
    p = model.source
    posterior = leave_one_out(
        calibrated, p, groups, center=center, concentration=concentration
    )
    correction = _logit(calibrated) - _logit(scores) + _logit(posterior) - _logit(p)
    return np.exp(np.clip(correction, -18.0, 18.0))
