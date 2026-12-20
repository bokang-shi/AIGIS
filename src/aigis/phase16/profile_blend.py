"""Expected AP under a measured profile and a conventional independent ranking."""

from __future__ import annotations

import numpy as np

from .profile_ranking import optimal_order


def multihit(probability, weights):
    """Probability of recording two or more targets, conditional on at least one."""
    x = np.asarray(probability, dtype="d")
    p0 = np.ones_like(x[:, 0])
    p1 = np.zeros_like(p0)
    for i in range(x.shape[1]):
        p = x[:, i]
        p1 = (1.0 - p) * p1 + p * p0
        p0 *= 1.0 - p
    nonzero = np.sum(weights * (1.0 - p0), axis=1)
    two = np.sum(weights * (1.0 - p0 - p1), axis=1)
    return np.clip(
        np.divide(two, nonzero, out=np.zeros_like(two), where=nonzero > 0.0), 0.0, 1.0
    )


def blend_order(first, pair, other_first, other_pair, mixing):
    """Linear mixing of expected gains equals mixing the complete probability laws."""
    alpha = np.asarray(mixing, dtype=np.float64).reshape(-1, 1)
    if not np.all((0 <= alpha) & (alpha <= 1)):
        raise ValueError("Expected weights between 0 and 1")
    if len(alpha) not in (1, len(first)):
        raise ValueError("Supply one mixing coefficient or one per row")
    a = first * alpha + other_first * (1.0 - alpha)
    b = pair * alpha[:, :, None] + other_pair * (1.0 - alpha[:, :, None])
    return optimal_order(a, b)
