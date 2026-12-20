"""Exact profile-size probabilities, both by molecule and conditional on a target.

For an integer threshold h, return P(D>=h), P(D>=h | Y_i=1), and P(Y_i=1).
The count D covers the input candidate list. Each candidate can therefore
receive its own blending weight without using a measured label at inference.
"""

from __future__ import annotations

import numpy as np


def route(probability, mass, threshold=5):
    p = np.asarray(probability, dtype=np.float64)
    pi = np.asarray(mass, dtype=np.float64)
    n, k, s = p.shape
    if not 1 <= threshold <= k or pi.shape != (n, s):
        raise ValueError("Unexpected state shape or threshold")
    if (
        not np.all((p >= 0.0) & (p <= 1.0))
        or np.any(pi < 0.0)
        or not np.allclose(pi.sum(1), 1.0)
    ):
        raise ValueError("Check probabilities")
    pi = pi / pi.sum(1)[:, None]
    marginal = (p * pi[:, None, :]).sum(2)
    # Prefix and suffix recurrences never divide by 1-p, even for a
    # deterministically recorded target. Higher counts can be discarded.
    count = np.zeros((n, s, threshold), dtype=np.float64)
    count[:, :, 0] = 1.0
    left = np.empty((k, n, s, threshold - 1), dtype=np.float64)
    for j in range(k):
        left[j] = count[:, :, : threshold - 1]
        q = p[:, j, :, None]
        tmp = (1.0 - q) * count
        tmp[:, :, 1:] += q * count[:, :, :-1]
        count = tmp
    whole = np.clip(1.0 - (count.sum(2) * pi).sum(1), 0.0, 1.0)
    right = np.zeros_like(count)
    right[:, :, 0] = 1.0
    conditional = np.zeros_like(marginal)
    for j in reversed(range(k)):
        # Given inclusion, D<h iff the other positions contribute <=h-2.
        cumulative = np.cumsum(right[:, :, : threshold - 1], axis=2)
        small = (left[j] * cumulative[:, :, ::-1]).sum(2)
        joint = (p[:, j, :] * (1.0 - small) * pi).sum(1)
        conditional[:, j] = np.divide(
            joint, marginal[:, j], out=whole.copy(), where=marginal[:, j] > 0.0
        )
        q = p[:, j, :, None]
        tmp = (1.0 - q) * right
        tmp[:, :, 1:] += q * right[:, :, :-1]
        right = tmp
    return whole, np.clip(conditional, 0.0, 1.0), marginal
