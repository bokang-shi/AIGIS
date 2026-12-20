"""Decompose a rank-weighted dose signal into exposure and local polarity.

Assay annotations may be absent. Each measured ligand can contribute at most
one unit of total weight to a given target, even with repeated documents.
"""

from __future__ import annotations

import numpy as np


def decompose(query, rank, target, donor, label, shape, *, half_life=10.0):
    """Compute weighted evidence with a uniform-orientation control per target.

    The control preserves total chemical exposure for each query and target.
    Among the retained measured ligands it replaces the observed signs by
    their unweighted mean. The difference isolates the effect of weighting
    by neighbour order on sign balance, with identical measured neighbours.
    """
    q, r, t, d, sign = map(np.asarray, (query, rank, target, donor, label))
    if any(x.shape != q.shape for x in (r, t, d, sign)) or q.ndim != 1:
        raise ValueError("Supply equally sized observation arrays")
    if (
        len(shape) != 2
        or min(shape) < 1
        or not np.isfinite(half_life)
        or half_life <= 0
    ):
        raise ValueError("Check output dimensions and decay")
    for field in (q, t, r, d):
        if field.dtype.kind not in "iu" or np.any(field < 0):
            raise ValueError("Expected nonnegative indices")
    if (
        np.any(q >= shape[0])
        or np.any(t >= shape[1])
        or not np.isin(sign, [-1, 1]).all()
    ):
        raise ValueError("Invalid position or dose label")
    cell = q.astype("i8") * shape[1] + t
    order = np.lexsort((d, cell))
    v, a, b, y = cell[order], d[order], r[order], sign[order]
    first = (
        np.flatnonzero(np.r_[True, (v[1:] != v[:-1]) | (a[1:] != a[:-1])])
        if len(v)
        else np.array([], int)
    )
    if len(first):
        if np.any(np.maximum.reduceat(b, first) != np.minimum.reduceat(b, first)):
            raise ValueError("Deduplicate donor ranks before scoring")
        y = np.add.reduceat(y.astype("d"), first) / np.diff(np.r_[first, len(y)])
    cells = v[first]
    weight = np.exp2(-b[first].astype("d") / half_life)

    def tally(value):
        return (
            np.bincount(cells, weights=value, minlength=shape[0] * shape[1])
            .reshape(shape)
            .astype("d")
        )

    count = tally(np.ones(len(first)))
    positive = tally(weight * (1.0 + y) * 0.5)
    negative = tally(weight * (1.0 - y) * 0.5)
    mass = positive + negative
    fraction = tally((1.0 + y) * 0.5) / np.maximum(1.0, count)
    actual = np.log1p(positive) - np.log1p(negative)
    expected = np.log1p(mass * fraction) - np.log1p(mass * (1.0 - fraction))
    return {
        "availability": np.log1p(mass),
        "signed": actual,
        "uniform": expected,
        "change": actual - expected,
        "centred": positive - mass * fraction,
        "references": count,
    }
