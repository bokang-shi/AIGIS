"""Correct for true records missing from the finite candidate list.

The true denominator for AP is every recorded target for the molecule.
Let d denote those in the candidate list and t the total. Learn
E[d/t | d, structure evidence] on held source predictions. At inference
d is never supplied. Marginalise over the fitted count distribution.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .profile_size_order import moments


def evidence(probability, frequency):
    """Summary of estimated within-slate support, no target annotations."""
    p = np.asarray(probability, dtype="d")
    f = np.asarray(frequency, dtype="d")
    if f.shape != p.shape or not np.all((p >= 0.0) & (p <= 1.0)) or np.any(f < 0.0):
        raise ValueError("Expected valid probabilities and reference counts")
    n, k = p.shape
    order = np.argsort(-p, axis=1, kind="stable")
    top = p[np.arange(n)[:, None], order]
    total = p.sum(1)
    w = p / np.maximum(1.0e-12, total[:, None])
    space = 1.0 - (w * w).sum(1)
    freq = np.log1p(f)
    return np.column_stack(
        (
            np.log1p(total),
            np.log1p((p * p).sum(1)),
            top[:, 0],
            top[:, : min(10, k)].sum(1) / np.maximum(1.0e-12, total),
            space,
            (w * freq).sum(1),
            freq.mean(1),
            freq.std(1),
            np.mean(f <= 70, axis=1),
        )
    )


def _matrix(x, degree):
    d = np.log1p(degree).reshape(-1, 1)
    return np.column_stack((np.ones(len(d)), d, d * d, x, d * x))


def fit(summary, inside, total, *, chemistry=True, ridge=3.0):
    """Fractional logistic regression gives the conditional mean coverage."""
    d = np.asarray(inside, dtype="d")
    size = np.asarray(total, dtype="d")
    if (
        d.ndim != 1
        or size.shape != d.shape
        or len(d) != len(summary)
        or (d > size).any()
        or (d < 0.0).any()
        or (size <= 0.0).any()
    ):
        raise ValueError("Expected in-slate and full counts for training only")
    use = d > 0.0
    if not use.any():
        raise ValueError("No recorded labels on supplied slates")
    x = np.asarray(summary, dtype="d")[use]
    if not chemistry:
        x = x[:, :0]
    y = d[use] / size[use]
    f = _matrix(x, d[use])
    center = f.mean(0)
    center[0] = 0.0
    scale = np.maximum(0.05, f.std(0))
    scale[0] = 1.0
    design = (f - center) / scale
    strength = np.full(len(scale), float(ridge))
    strength[0] = 0.5

    def cost(t):
        z = design @ t
        penalty = strength * t
        loss = np.logaddexp(0.0, z).sum() - y @ z + 0.5 * (penalty @ t)
        grad = design.T @ (expit(z) - y) + penalty
        return loss, grad

    result = minimize(
        cost,
        np.zeros(len(scale)),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 250, "ftol": 1.0e-11, "maxcor": 28},
    )
    if not result.success:
        raise ArithmeticError(result.message)
    return {
        "used": int(use.sum()),
        "chemistry": bool(chemistry),
        "ridge": float(ridge),
        "training_mean": float(y.mean()),
        "coefficients": result.x.tolist(),
        "center": center.tolist(),
        "scale": scale.tolist(),
    }


def estimate(summary, model, k):
    """Return a possible coverage value for every integer count 0..K."""
    x = np.asarray(summary, dtype="d")
    if not model["chemistry"]:
        x = x[:, :0]
    result = np.empty((len(x), k + 1))
    result[:, 0] = 1.0  # zero labels contribute zero AP under every denominator
    for count in range(1, k + 1):
        f = _matrix(x, np.full(len(x), count))
        result[:, count] = expit(
            ((f - model["center"]) / model["scale"]) @ model["coefficients"]
        )
    return result


def corrected(utility, law, positions, fractions, threshold=5):
    """Estimate AP moments accounting for targets missing outside the slate.

    The correction assumes that given d and the query summaries, the
    expected fraction d/t is unchanged by the identities of positive
    targets. Membership is intentionally fixed by the caller.
    """
    w = np.asarray(law, dtype="d")
    coverage = np.asarray(fractions, dtype="d")
    if (
        w.shape[::2] != coverage.shape
        or not np.all((coverage >= 0.0) & (coverage <= 1.0))
        or not np.allclose(w.sum((1, 2)), 1.0)
    ):
        raise ValueError("Align the fractions with each possible count")
    target = w * coverage[:, None, :]
    normal = target.sum((1, 2))
    if (normal <= 0.0).any():
        raise ValueError("No mass remaining for AP calculation")
    a, b, _ = moments(utility, target / normal[:, None, None], positions, threshold)
    return a * normal[:, None], b * normal[:, None, None]
