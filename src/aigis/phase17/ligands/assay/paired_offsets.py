"""Jointly calibrate single-compound ranking and reversal margins."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def loss(margin, weight, first, second, paired_weight, *, slope=0.0, bias=0.0):
    """Evaluate the scalar loss and its gradient on signed margins.

    first, second address opposite preferences for a shared target pair.
    Their sum cancels any target intercept. Half their difference is a
    target-pair offset. Penalising that offset can bring both predictions
    to the correct side of zero without requiring a second query at test.
    """
    if margin.ndim != 1 or margin.shape != weight.shape or min(slope, bias) < 0:
        raise ValueError(
            "Supply equal-length signed margins, weights and nonnegative trade-offs"
        )
    value = weight @ np.logaddexp(0.0, -margin)
    grad = -weight * expit(-margin)
    if not slope and not bias:
        return value, grad
    if (
        not len(first)
        or first.shape != second.shape
        or first.shape != paired_weight.shape
    ):
        raise ValueError("Use aligned indices and weights for opposed pairs")
    delta = margin[first] + margin[second]
    mid = 0.5 * (margin[first] - margin[second])
    value += slope * (paired_weight @ np.logaddexp(0.0, -delta))
    value += bias * (paired_weight @ (np.logaddexp(mid, -mid) - np.log(2.0)))
    a = -slope * paired_weight * expit(-delta)
    b = 0.5 * bias * paired_weight * np.tanh(mid)
    grad += np.bincount(first, weights=a + b, minlength=len(margin))
    grad += np.bincount(second, weights=a - b, minlength=len(margin))
    return value, grad


def fit(
    features,
    left,
    right,
    weight,
    first,
    second,
    paired_weight,
    *,
    ridge=0.015,
    slope=0.0,
    bias=0.0,
):
    """Fit one coefficient per scalar target descriptor.

    Each column is normalised by its ordinary contrast RMS. Inputs need
    only be present at the selected training positions. Solving on cell
    logits avoids a large repeated pair-by-descriptor matrix.
    """
    if features.ndim != 2 or not features.size or not np.isfinite(features).all():
        raise ValueError("Supply finite cell descriptors")
    if (
        not len(weight)
        or not np.all(np.isfinite(weight) & (weight > 0.0))
        or not ridge > 0.0
    ):
        raise ValueError("Use positive contrast weights and regularisation")
    if min(slope, bias) < 0 or not np.isfinite([ridge, slope, bias]).all():
        raise ValueError("Invalid loss coefficients")
    for ids, n, m in (
        (left, len(weight), len(features)),
        (right, len(weight), len(features)),
        (first, len(paired_weight), len(weight)),
        (second, len(paired_weight), len(weight)),
    ):
        if (
            ids.shape != (n,)
            or ids.dtype.kind not in "iu"
            or np.any((ids < 0) | (ids >= m))
        ):
            raise ValueError("Contrast index out of range")
    if (
        np.any(left == right)
        or np.any(first == second)
        or weight.ndim != 1
        or paired_weight.ndim != 1
    ):
        raise ValueError("Use two distinct entries per comparison")
    if np.any(paired_weight <= 0.0) or not np.isfinite(paired_weight).all():
        raise ValueError("Use strictly positive paired weights")
    w = weight / weight.sum()
    p = paired_weight / paired_weight.sum() if len(paired_weight) else paired_weight
    cells, index = np.unique(np.r_[left, right], return_inverse=True)
    l, r = np.split(index, 2)
    x = features[cells].astype("d")
    moment = np.zeros(x.shape[1])
    for a in range(0, len(l), 8192):
        sl = slice(a, a + 8192)
        moment += w[sl] @ np.square(x[l[sl]] - x[r[sl]])
    scale = np.sqrt(moment).clip(0.05)
    x /= scale

    def score(beta):
        forecast = x @ beta
        intervals = forecast[l] - forecast[r]
        value, g = loss(intervals, w, first, second, p, slope=slope, bias=bias)
        back = np.bincount(l, weights=g, minlength=len(x)) - np.bincount(
            r, weights=g, minlength=len(x)
        )
        return value + 0.5 * ridge * (beta @ beta), back @ x + ridge * beta

    result = minimize(
        score,
        np.zeros(x.shape[1]),
        method="L-BFGS-B",
        jac=True,
        options={"ftol": 1.0e-10, "gtol": 1.0e-7, "maxiter": 250},
    )
    if not result.success:
        raise ArithmeticError(result.message)
    return result.x / scale
