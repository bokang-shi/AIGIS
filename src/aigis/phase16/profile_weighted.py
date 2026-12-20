"""Exact ranking moments if small and large profiles have different weights.

D is the number of recorded memberships inside the supplied candidate pool.
The ratio multiplies the original mixture on D >= threshold. The resulting
law is generally not a product mixture with the original state scores.
"""

from __future__ import annotations

import numpy as np

from .profile_ranking import moments


def weighted_moments(probabilities, weight, subset, ratio, threshold=5):
    """Return E[Y_i/D], E[Y_i Y_j/D] and E[Y_i] for the subset, plus Z.

    D=0 contributes zero. The first two expectations suffice for optimal AP
    ordering, and the third is the optimal marginal ordering for hit at one.
    """
    prob = np.asarray(probabilities, dtype="d")
    w = np.asarray(weight, dtype="d")
    idx = np.asarray(subset)
    n, k, s = prob.shape
    r = np.broadcast_to(np.asarray(ratio, dtype="d"), (n,))
    if not 2 <= threshold <= k or np.any(r <= 0.0) or not np.isfinite(r).all():
        raise ValueError("Expected h between 2 and k and a positive odds ratio")
    # Unshifted first and pair moments, also performs input checks.
    aa, bb = moments(prob, w, idx)
    w = w / w.sum(1, keepdims=True)
    row = np.arange(n)[:, None]
    m = idx.shape[1]
    selected = np.zeros((n, k), bool)
    selected[row, idx] = True
    p = prob[row, idx].transpose(0, 2, 1)
    outside = prob[~selected].reshape(n, k - m, s).transpose(0, 2, 1)
    poly = np.zeros((n, s, threshold))
    poly[..., 0] = 1.0

    def mult(a, q):
        # Polynomial multiplication by the factor (1-q + q*t),
        # retaining all powers t^d up to d=h-1.
        val = (1.0 - q) * a
        val[..., 1:] += q * a[..., :-1]
        return val

    for j in range(k - m):
        poly = mult(poly, outside[:, :, j, None])
    # Include one full polynomial, one omission per singleton, then one
    # omission per unordered pair. Algebra uses no divisions by p or 1-p.
    i, j = np.triu_indices(m, 1)
    skip = np.zeros((m, 1 + m + len(i)), bool)
    skip[np.arange(m), 1 + np.arange(m)] = True
    skip[i, 1 + m + np.arange(len(i))] = True
    skip[j, 1 + m + np.arange(len(i))] = True
    coeff = poly[:, :, None, :]
    for pos in range(m):
        q = p[:, :, pos, None, None] * (~skip[pos])[None, None, :, None]
        coeff = mult(coeff, q)
    low = coeff[:, :, 0].sum(-1)
    c0 = (w * low).sum(1)
    norm = c0 + (1.0 - c0) * r
    first = coeff[:, :, 1 : 1 + m, : threshold - 1]
    second = coeff[:, :, 1 + m :, : threshold - 2]
    p1 = w[:, :, None] * p
    c1 = (p1 * (first / np.arange(1, threshold)).sum(-1)).sum(1)
    c2 = (p1[:, :, i] * p[:, :, j] * (second / np.arange(2, threshold)).sum(-1)).sum(1)
    a = (r[:, None] * aa[row, idx] + (1.0 - r[:, None]) * c1) / norm[:, None]
    pair = (r[:, None] * bb[:, i, j] + (1.0 - r[:, None]) * c2) / norm[:, None]
    b = np.zeros_like(bb)
    b[:, i, j] = b[:, j, i] = pair
    rare = (p1 * first.sum(-1)).sum(1)
    mean = (r[:, None] * p1.sum(1) + (1.0 - r[:, None]) * rare) / norm[:, None]
    return a, b, mean, norm
