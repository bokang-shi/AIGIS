"""Correct the entire distribution of the number of reported targets.

Return count-bin probabilities and joint probabilities with each target.
The recalibration and cohort estimators only see source outcomes and
unlabelled destination structures respectively.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from .profile_cardinality import count_law, include, transitions

DEFAULT = (1, 2, 5, 10, 20)


def components(states, weights, limits=DEFAULT):
    """Return P(width bin) and P(target present AND width bin).

    Compute the reverse transition conditional on every subset size in
    log space. Integrate it separately with the original mass of each bin.
    Nonnegative recurrences preserve relative accuracy in very small tails.
    """
    z = np.asarray(states, dtype="d")
    law = count_law(z, weights)
    n, k, s = z.shape
    if not 0 < min(limits) <= max(limits) <= k or tuple(sorted(set(limits))) != tuple(
        limits
    ):
        raise ValueError("Choose distinct increasing cut points inside the slate")
    d = np.searchsorted(limits, np.arange(k + 1), side="right")
    bins = len(limits) + 1
    mass = law.sum(1) @ np.eye(bins)[d]
    result = np.zeros((n, k, bins))
    flat = law.reshape(n * s, k + 1)
    _, trans = transitions(z.transpose(0, 2, 1).reshape(n * s, k))
    for ix in range(bins):
        use = d == ix
        highest = np.flatnonzero(use)[-1]
        if highest == 0:
            continue
        selected = np.where(use[None, : highest + 1], flat[:, : highest + 1], 0.0)
        m = include(trans[:, :, : highest + 1], selected)
        result[:, :, ix] = m.reshape(n, s, k).sum(1)
    expected = (law.sum(1) * np.arange(k + 1)) @ np.eye(bins)[d]
    if not np.allclose(result.sum(1), expected, rtol=1.0e-8, atol=1.0e-10):
        raise ArithmeticError("Mass/count inconsistency")
    return mass, result


def _logs(rows):
    return np.log(np.maximum(rows, 1.0e-14))


@dataclass(frozen=True)
class Rates:
    source: list
    intercept: list
    slope: float

    def predict(self, probs):
        return softmax(np.asarray(self.intercept) + self.slope * _logs(probs), axis=-1)


def calibrate(probabilities, widths, limits=DEFAULT):
    """Common temperature and bin-dependent offset on held source scores."""
    p = np.asarray(probabilities, dtype="d")
    n, m = p.shape
    y = np.asarray(widths)
    if y.shape != (n,) or m != len(limits) + 1 or np.any(y < 0):
        raise ValueError("Expect one source width per distribution")
    truth = np.searchsorted(limits, y, side="right")
    q = np.eye(m)[truth]
    source = (q.sum(0) + 0.5) / (n + 0.5 * m)
    logs = _logs(p)
    origin = np.r_[np.zeros(m), 1.0]

    def loss(t):
        z = t[:-1] + t[-1] * logs
        err = softmax(z, axis=1) - q
        dev = t - origin
        objective = logsumexp(z, axis=1).sum() - (z * q).sum() + 0.5 * (dev @ dev)
        return objective, np.r_[err.sum(0), (err * logs).sum()] + dev

    result = minimize(
        loss,
        origin,
        jac=True,
        method="L-BFGS-B",
        bounds=[(None, None)] * m + [(0.0, None)],
        options={"ftol": 1.0e-12, "maxiter": 150},
    )
    if not result.success:
        raise ArithmeticError(result.message)
    return Rates(source.tolist(), result.x[:-1].tolist(), float(result.x[-1]))


def estimate(probabilities, source, *, center=None, concentration=2.0):
    """MAP under count-label shift via a simplex-constrained likelihood.

    Prior log-density is concentration times the mean log proportion,
    weighted by the centre. The objective is strictly convex on the
    negative log-likelihood scale. The iterative Newton direction is the
    constrained optimum of its local quadratic under sum(direction)=0.
    """
    p = np.asarray(probabilities, dtype="d")
    s = np.asarray(source, dtype="d")
    c = s.copy() if center is None else np.asarray(center, dtype="d")
    if (
        p.ndim != 2
        or s.shape != (p.shape[1],)
        or c.shape != s.shape
        or np.any(p < 0)
        or np.any(c <= 0)
        or np.any(s <= 0)
        or concentration <= 0.0
        or not np.allclose(p.sum(1), 1.0)
        or not np.isclose(c.sum(), 1.0)
        or not np.isclose(s.sum(), 1.0)
    ):
        raise ValueError("Supply valid mass functions and an interior positive prior")
    u = p / s
    prior = concentration * c
    v = c.copy()

    def score(theta):
        return np.log(u @ theta).sum() + prior @ np.log(theta)

    for _ in range(120):
        normal = u @ v
        a = u / normal[:, None]
        grad = a.sum(0) + prior / v
        h = a.T @ a + np.diag(prior / v**2)
        both = np.linalg.solve(h, np.column_stack([grad, np.ones(len(v))]))
        step = both[:, 0] - both[:, 1] * (both[:, 0].sum() / both[:, 1].sum())
        improvement = step @ grad
        if improvement < 1.0e-11 or np.max(np.abs(step)) < 1.0e-13:
            return v / v.sum()
        bad = step < 0
        scale = min(1.0, 0.98 * float(np.min(-v[bad] / step[bad])))
        base = score(v)
        for _ in range(55):
            candidate = v + scale * step
            if score(candidate) >= base + 1.0e-4 * scale * improvement - 1.0e-10:
                break
            scale *= 0.5
        else:
            raise ArithmeticError("Search failure in cohort prevalence")
        v = candidate / candidate.sum()
    raise ArithmeticError("No convergence in cohort prevalence")


def reweight(base, joint, probabilities):
    """Change width probabilities and keep target probabilities within bins."""
    p, q = np.asarray(base, dtype="d"), np.asarray(probabilities, dtype="d")
    h = np.asarray(joint, dtype="d")
    if p.shape != q.shape or h.shape[::2] != p.shape or np.any(p < 0) or np.any(q < 0):
        raise ValueError("Expected aligned bin and candidate arrays")
    # Disallow extrapolation to a bin absent from the source law entirely.
    q = np.where(p > 0, q, 0.0)
    if np.any(q.sum(1) <= 0.0):
        raise ValueError("Required bin has no mass")
    q /= q.sum(1, keepdims=True)
    scale = np.divide(q, p, out=np.zeros_like(p), where=p > 0)
    m = np.einsum("nkr,nr->nk", h, scale)
    if np.any(m > 1.0 + 1.0e-6):
        raise ArithmeticError("Probability above one")
    return np.minimum(m, 1.0)
