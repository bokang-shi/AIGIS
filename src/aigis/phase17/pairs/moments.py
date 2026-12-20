"""Class-specific molecular, protein and joint neighbourhood moments."""

import numpy as np


def neighbourhood_moments(d, p, labels, weights=None):
    """Return [queries, 2, m*p + m + p] moments for nonnegative similarities.

    d and p have shape [queries, observations, channels]. Channel counts
    may differ between drug and receptor. Reference rows must already be
    filtered. Pass a separate nonnegative mass for each observation.
    """
    d = np.asarray(d, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(labels)
    if d.ndim != 3 or p.ndim != 3 or d.shape[:2] != p.shape[:2]:
        raise ValueError("Mismatched reference axes")
    if (
        not np.isfinite(d).all()
        or not np.isfinite(p).all()
        or d.min() < 0
        or p.min() < 0
    ):
        raise ValueError("Similarities must be finite and nonnegative")
    if y.shape != (d.shape[1],) or set(y.tolist()) != {0, 1}:
        raise ValueError("Both response classes must be present")
    w = np.ones(len(y)) if weights is None else np.asarray(weights, dtype=np.float64)
    if w.shape != y.shape or not np.isfinite(w).all() or np.any(w < 0):
        raise ValueError("Invalid donor weights")
    rows = []
    for sign in (0, 1):
        v = w * (y == sign)
        if v.sum() <= 0:
            raise ValueError("Both classes need positive mass")
        v = v / v.sum()
        joint = (d.transpose(0, 2, 1) * v) @ p
        a = v @ d
        b = v @ p
        rows.append(np.concatenate([joint.reshape(len(d), -1), a, b], axis=1))
    return np.stack(rows, axis=1)


def interaction_features(moments, m=8, t=8, eps=1e-7):
    """Return molecule, receptor and conditional pairing fields for both labels."""
    a = np.asarray(moments)
    n = len(a)
    size = m * t
    if a.shape != (n, 2, size + m + t) or not np.isfinite(a).all() or np.any(a < 0):
        raise ValueError("Invalid moment matrix")
    h = np.log(a.clip(eps))
    l = h[:, :, size : size + m]
    p = h[:, :, size + m :]
    joint = h[:, :, :size].reshape(n, 2, m, t)
    c = joint - l[:, :, :, None] - p[:, :, None, :]

    def channels(v):
        return np.stack([v[:, 1] - v[:, 0], (v[:, 1] + v[:, 0]) / 2], axis=1)

    return channels(l), channels(p), channels(c)
