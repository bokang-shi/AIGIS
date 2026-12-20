"""Conditional-set calibration of new evidence on a fixed slate.

Training consumes a binary outcome matrix. At inference only candidate
features and the already trained parent scores are needed. No fitted molecule
intercept, expected profile size or externally supplied label is needed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from .challenger import conditional_marginals


def covariance(score, mask, count):
    """Exact first and second moments of a weighted, fixed-size subset.

    To compute the probability that both i and j occur, condition on i,
    remove it, decrease the remaining budget by one, and rerun the subset
    recurrence. This treats tied logits without a difference quotient.
    """
    mask = np.asarray(mask)
    score = np.asarray(score, dtype=np.float64)
    count = np.asarray(count)
    p = conditional_marginals(score, mask, count)
    n, k = p.shape
    # The elementary symmetric polynomial in the recurrence is centred.
    # Enforce its numerical guard even after deletion of the strongest target.
    hi = np.where(mask, score, -np.inf).max(1)
    lo = np.where(mask, score, np.inf).min(1)
    if np.any(hi - lo > 23.0):
        raise ValueError("Rescale before computing set covariance")
    pair = np.zeros((n, k, k), dtype="d")
    for j in range(k):
        ix = np.flatnonzero((count > 1) & mask[:, j])
        if not len(ix):
            continue
        remaining = mask[ix].copy()
        remaining[:, j] = False
        pair[ix, j] = p[ix, j, None] * conditional_marginals(
            score[ix], remaining, count[ix] - 1
        )
    diagonal = np.arange(k)
    pair[:, diagonal, diagonal] = p
    fisher = 0.5 * (pair + pair.transpose(0, 2, 1)) - p[:, :, None] * p[:, None, :]
    if np.max(np.abs(fisher.sum(2)), initial=0.0) > 1.0e-8:
        raise FloatingPointError("Covariance must annihilate the constant direction")
    return p, fisher


@dataclass(frozen=True)
class Curvature:
    scale: float
    gradient: np.ndarray
    information: np.ndarray
    size: int


def profile(parent, labels, available):
    """Fit a positive inverse temperature on training slates only.

    Only rows with a mixture of reported and unreported targets within
    the eligible positions contribute to conditional estimation. Constant
    row shifts vanish. The scalar cannot reorder a single parent slate.
    """
    if not (parent.shape == labels.shape == available.shape) or parent.ndim != 2:
        raise ValueError("Use one score and one binary measurement per candidate")
    if (
        not np.isfinite(parent).all()
        or not np.isin(labels, (0, 1)).all()
        or available.dtype != bool
    ):
        raise ValueError("Check the training inputs")
    counts = (available * labels).sum(1).astype("i4")
    width = available.sum(1)
    rows = np.flatnonzero((counts > 0) & (counts < width))
    if not len(rows):
        raise ValueError("No informative training rows")
    z = parent[rows].astype("d")
    eligible = available[rows]
    target = eligible * labels[rows]
    z -= (z * eligible).sum(1, keepdims=True) / width[rows, None]
    z = np.clip(z, -4.0, 4.0)

    def derivative(s):
        prob = conditional_marginals(z * s, eligible, counts[rows])
        return np.sum(z * (prob - target))

    a, b = 0.20, 2.75
    if derivative(a) >= 0.0:
        scale = a
    elif derivative(b) <= 0.0:
        scale = b
    else:
        scale = float(brentq(derivative, a, b, xtol=1.0e-7))
    p, info = covariance(z * scale, eligible, counts[rows])
    return rows, Curvature(scale, target - p, info, len(rows))


@dataclass(frozen=True)
class Likelihood:
    """Linear information on the candidate contrast, averaged over queries."""

    scale: float
    gradient: np.ndarray
    information: np.ndarray


def moments(fields, rows, curve, *, block=256):
    if fields.shape[1] != curve.gradient.shape[1] or fields.ndim != 3 or block < 1:
        raise ValueError("Invalid feature block")
    if len(rows) != curve.size or np.any(rows < 0) or np.any(rows >= len(fields)):
        raise ValueError("Unknown training rows")
    d = fields.shape[-1]
    gram = np.zeros((d, d), "d")
    rhs = np.zeros(d, "d")
    for start in range(0, len(rows), block):
        part = slice(start, start + block)
        design = np.asarray(fields[rows[part]], dtype="d")
        # Remove any common shift to avoid cancellation by large intercepts.
        design -= design.mean(1, keepdims=True)
        mass = (curve.information[part] @ design).reshape(-1, d)
        x = design.reshape(-1, d)
        gram += x.T @ mass
        rhs += x.T @ curve.gradient[part].ravel()
    if not np.isfinite(rhs).all() or not np.isfinite(gram).all():
        raise FloatingPointError("Nonfinite training moments")
    return Likelihood(curve.scale, rhs / curve.size, 0.5 * (gram + gram.T) / curve.size)


def update(model, extra, known=(), *, ridge=0.18, radius=0.22):
    """Partially regress the incoming signals on the established evidence.

    Solve a regularised information step in this complementary subspace.
    A cap on the expected squared log-odds change limits sensitivity to rare
    features. Return coefficients on the original score scale.
    """
    g, H = model.gradient, model.information
    new, old = np.asarray(extra, dtype=int), np.asarray(known, dtype=int)
    all_ids = np.r_[old, new]
    if (
        not len(new)
        or np.unique(all_ids).size != len(all_ids)
        or all_ids.min() < 0
        or all_ids.max() >= len(g)
    ):
        raise ValueError("Disjoint feature columns are required")
    if ridge <= 0 or radius <= 0:
        raise ValueError("Use positive regularisation")
    op = np.eye(len(g))[:, new]
    if len(old):
        matrix = H[np.ix_(old, old)].copy()
        matrix[np.diag_indices(len(old))] += 1.0e-3 * np.maximum(
            matrix.diagonal(), 1.0e-6
        )
        op[old] = -np.linalg.solve(matrix, H[np.ix_(old, new)])
    info = op.T @ H @ op
    penalty = ridge * np.maximum(
        np.maximum(info.diagonal(), 0.02 * H.diagonal()[new]), 1.0e-6
    )
    delta = op @ np.linalg.solve(info + np.diag(penalty), op.T @ g)
    size = np.sqrt(max(0.0, delta @ H @ delta))
    return delta * (min(1.0, radius / max(size, 1.0e-12)) / model.scale)


def apply(fields, coefficients, *, bound=0.35):
    """Apply a fitted update. The candidate mean is arbitrary and removed."""
    if fields.ndim != 3 or fields.shape[-1] != len(coefficients) or bound <= 0:
        raise ValueError("Mismatched projection")
    x = fields @ np.asarray(coefficients, dtype=fields.dtype)
    if not np.isfinite(x).all():
        raise FloatingPointError("Invalid update")
    return np.clip(x - x.mean(1, keepdims=True), -bound, bound)
