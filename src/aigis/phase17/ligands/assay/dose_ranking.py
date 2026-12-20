"""Convert independently scored candidates to net pairwise support."""

from __future__ import annotations

import numpy as np


def support(density):
    """One historical exposure at Dice .60 contributes .5 credibility."""
    d = np.asarray(density, dtype="d")
    if d.ndim != 2 or not np.isfinite(d).all() or np.any(d < 0):
        raise ValueError("Expected one finite exposure mass per candidate")
    return d / (d + 0.6**8)


def tournament(scores, density):
    """An unsupported candidate has no influence on any comparison.

    Pair credit is attenuated by the support of both targets. A common
    normaliser ensures that a point won by i is exactly a point lost by j.
    """
    score = np.asarray(scores, dtype="d")
    credibility = support(density)
    if score.shape != credibility.shape or not np.isfinite(score).all():
        raise ValueError("Expected aligned scores and support")
    contrast = np.tanh(0.5 * (score[:, :, None] - score[:, None, :]))
    w = np.sqrt(credibility[:, :, None] * credibility[:, None, :])
    return (contrast * w).sum(2) / np.sqrt(1.0 + credibility.sum(1, keepdims=True))


def reordered(ids, display, change, coefficient):
    """Return the same members, retaining the old order on exact ties."""
    if not (ids.shape == display.shape == change.shape) or ids.ndim != 2:
        raise ValueError("Mismatched prediction fields")
    if not np.isfinite(coefficient) or not np.isfinite(display + change).all():
        raise ValueError("Expected finite inputs")
    if np.any(np.diff(display, axis=1) > 1.0e-7):
        raise ValueError("Original list must already be sorted")
    rank = np.argsort(-(display + coefficient * change), axis=1, kind="stable")
    return np.take_along_axis(ids, rank, axis=1)
