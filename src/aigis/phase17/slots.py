"""Route a predicted support mix into independently ordered receptor pools."""

import numpy as np


def top_rows(scores, n):
    """Take descending scores, resolving exact boundary ties by catalogue order."""
    if (
        scores.ndim != 2
        or n < 1
        or scores.shape[1] < n
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Need at least n finite scores per query")
    idx = np.argpartition(-scores, n - 1, axis=1)[:, :n]
    idx.sort(axis=1)
    value = np.take_along_axis(scores, idx, axis=1)
    ordered = np.take_along_axis(idx, np.argsort(-value, axis=1, kind="stable"), axis=1)
    margin = np.take_along_axis(scores, ordered[:, [-1]], axis=1)
    ambiguous = (scores >= margin).sum(1) > n
    if ambiguous.any():
        ordered[ambiguous] = np.argsort(-scores[ambiguous], axis=1, kind="stable")[
            :, :n
        ]
    return ordered


def priority_pools(evidence, group, n=10):
    """Produce per-group score orders, expressed in global target coordinates."""
    result = {}
    group = np.asarray(group)
    if group.shape != (evidence.shape[1],) or group.dtype.kind not in "biu":
        raise ValueError("One integer group per target required")
    for s in np.unique(group):
        ix = np.flatnonzero(group == s)
        result[s] = ix[top_rows(evidence[:, ix], min(n, len(ix)))]
    return result


def transport_order(original, group, pools):
    """Substitute the j-th best receptor in each group for its j-th awarded position.

    The groups must describe transferable support or annotations. They never
    depend on the test identity or on which pairs have held-out activity labels.
    """
    group = np.asarray(group)
    if original.ndim != 2 or original.dtype.kind not in "iu" or group.ndim != 1:
        raise ValueError("Expected a 2-D integer nomination panel and a 1-D partition")
    if np.any(original < 0) or np.any(original >= len(group)):
        raise ValueError("Target outside the catalogue")
    result = original.copy()
    cell = group[original]
    for g, selected in pools.items():
        inside = cell == g
        i, j = np.nonzero(inside)
        r = inside.cumsum(1)[i, j] - 1
        if len(i):
            if selected.shape[0] != len(original) or selected.shape[1] <= r.max():
                raise ValueError("Inadequate candidate pool")
            result[i, j] = selected[i, r]
    if (
        (result < 0).any()
        or (result >= len(group)).any()
        or not np.array_equal(group[result], cell)
    ):
        raise ValueError("Changed group exposure")
    if (np.diff(np.sort(result, axis=1), axis=1) == 0).any():
        raise ValueError("Duplicate receptor")
    return result
