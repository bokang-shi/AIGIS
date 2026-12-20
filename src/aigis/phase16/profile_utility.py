"""Optimise expected AP plus expected count at a fixed budget.

The membership reward is order invariant. Dynamic programming therefore
requires one order per candidate set regardless of how many terminal
objectives use it. Set ratio=1 for equal weight on expected AP and
expected precision. A zero ratio recovers AP alone.
"""

from __future__ import annotations

import numpy as np

from .profile_ranking import _states


def decisions(first, pair, marginal, budget, ratios=(0.0, 1.0), required=None):
    """Select an order for each ratio, optionally retaining nominated anchors."""
    a, b, p = (np.asarray(x, dtype="d") for x in (first, pair, marginal))
    n, m = a.shape
    if b.shape != (n, m, m) or p.shape != (n, m):
        raise ValueError("Expected first and membership n×m and pair n×m×m")
    if np.any(np.diagonal(b, axis1=1, axis2=2) != 0) or not np.all(
        (p >= 0.0) & (p <= 1.0)
    ):
        raise ValueError("Invalid diagonal or membership probabilities")
    masks, layers = _states(m, budget)
    scores = masks @ b + a[:, None, :]
    best = np.zeros((n, 1 << m), "d")
    back = np.zeros((n, 1 << m), "i1")
    for k, (ids, members, prev) in enumerate(layers, 1):
        trial = best[:, prev] + scores[:, ids[:, None], members] / k
        selected = trial.argmax(2)
        back[:, ids] = members[np.arange(len(ids))[None, :], selected]
        best[:, ids] = np.take_along_axis(trial, selected[:, :, None], 2)[:, :, 0]
    ids = layers[-1][0]
    ap = best[:, ids]
    precision = p @ masks[ids].T / budget
    if required is None:
        allowed = None
    else:
        anchors = np.asarray(required, dtype=bool)
        if anchors.shape != (n, m) or np.any(anchors.sum(1) > budget):
            raise ValueError("Cannot retain all requested anchors within this budget")
        codes = anchors.astype(np.int64) @ (1 << np.arange(m))
        allowed = (codes[:, None] & ids) == codes[:, None]
    out = {}
    row = np.arange(n)
    for ratio in ratios:
        if not np.isfinite(ratio) or ratio < 0:
            raise ValueError("Use finite nonnegative ratios")
        merit = ap + ratio * precision
        if allowed is not None:
            merit[~allowed] = -np.inf
        position = merit.argmax(1)
        mask = ids[position]
        order = np.empty((n, budget), dtype="i4")
        for i in range(budget - 1, -1, -1):
            chosen = back[row, mask].astype("i4")
            order[:, i] = chosen
            mask ^= 1 << chosen
        out[ratio] = order, ap[row, position], precision[row, position]
    return out
