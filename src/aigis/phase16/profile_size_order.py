"""Expected average precision under a count-conditioned target model.

Compute pair moments by following the exact reverse count process. The
mass at each step contains an unweighted and an AP-weighted count measure,
plus one AP-weighted measure for each designated target already processed.
No posterior samples or per-target assay labels are needed.
"""

from __future__ import annotations

import numpy as np

from .profile_cardinality import transitions


def _pass(score, mass, positions):
    n, k = score.shape
    m = positions.shape[1]
    d = mass.shape[1] - 1
    _, kernel = transitions(score, d)
    inverse = np.zeros(d + 1)
    inverse[1:] = 1.0 / np.arange(1, d + 1)
    jobs = np.zeros((n, 2 + m, d + 1))
    jobs[:, 0] = mass
    jobs[:, 1] = mass * inverse[None, :]
    index = np.full((n, k), -1, dtype="i4")
    row = np.arange(n)[:, None]
    index[row, positions] = np.arange(m)
    first = np.empty((n, k))
    probability = np.empty((n, k))
    pair = np.zeros((n, m, m))
    for j in range(k - 1, -1, -1):
        top = min(j + 1, d)
        used = jobs[:, :, 1 : top + 1] * kernel[:, None, j, 1 : top + 1]
        jobs[:, :, 1 : top + 1] -= used
        jobs[:, :, :top] += used
        probability[:, j] = used[:, 0].sum(1)
        first[:, j] = used[:, 1].sum(1)
        selected = np.flatnonzero(index[:, j] >= 0)
        if len(selected):
            slots = index[selected, j]
            pair[selected, slots, :] = used[selected, 2:, :].sum(-1)
            jobs[selected, slots + 2, :top] = used[selected, 1, :]
    return first, pair + pair.transpose(0, 2, 1), probability


def moments(utility, width, indices, threshold=5):
    """Return E[Y_i/D], E[Y_i Y_j/D] restricted to indices, and E[Y_i].

    D counts targets within all K proposals. Its posterior can come from
    any model. utility shape B x K x S x R, width B x S x (K+1). R=1
    shares scores across all counts. R=2 splits below and above threshold.
    """
    scores = np.asarray(utility, dtype="d")
    mass = np.asarray(width, dtype="d")
    pos = np.asarray(indices)
    n, k, s, r = scores.shape
    if pos.ndim != 2 or pos.shape[0] != n or pos.dtype.kind not in "iu":
        raise ValueError("Specify integer positions for each slate")
    if np.any((pos < 0) | (pos >= k)) or np.any(
        np.diff(np.sort(pos, axis=1), axis=1) == 0
    ):
        raise ValueError("Invalid positions")
    if r not in (1, 2) or mass.shape != (n, s, k + 1) or not 1 < threshold <= k:
        raise ValueError("Shape or threshold mismatch")
    if np.any(mass < 0) or not np.allclose(mass.sum((1, 2)), 1.0):
        raise ValueError("Invalid count mass")
    m = pos.shape[1]
    expanded = np.repeat(pos, s, axis=0)
    a = np.zeros((n * s, k))
    p = np.zeros_like(a)
    b = np.zeros((n * s, m, m))
    values = scores.transpose(0, 2, 1, 3).reshape(n * s, k, r)
    for i in range(r):
        w = mass.reshape(n * s, k + 1)
        if r == 2 and i == 0:
            w = w[:, :threshold]
        if r == 2 and i == 1:
            w = w.copy()
            w[:, :threshold] = 0.0
        da, db, dp = _pass(values[:, :, i], w, expanded)
        a += da
        b += db
        p += dp
    return (
        a.reshape(n, s, k).sum(1),
        b.reshape(n, s, m, m).sum(1),
        p.reshape(n, s, k).sum(1),
    )
