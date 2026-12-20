"""Degree- and support-matched relation controls with no new interaction data."""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix


def rewire(graph, groups, *, seed, rounds=12):
    """Exchange destinations between edges in the same destination group.

    Keep row weights, unweighted in/out degrees, and each source's histogram
    of destination groups exactly. Reject self links and repeated edges.
    This is a controlled perturbation, not a uniform random graph sampler.
    """
    g = csr_matrix(graph, copy=True)
    g.eliminate_zeros()
    n = g.shape[0]
    h = np.asarray(groups)
    if (
        g.shape != (n, n)
        or h.shape != (n,)
        or np.any(g.diagonal())
        or not g.has_canonical_format
    ):
        raise ValueError("A canonical, loop-free square relation is required.")
    if not np.isfinite(g.data).all() or rounds <= 0:
        raise ValueError("Invalid edges or number of rounds.")
    rows = np.repeat(np.arange(n), np.diff(g.indptr))
    old = g.indices.copy()
    cols = old.copy()
    cls = h[old]
    order = np.argsort(cls, kind="stable")
    _, start, count = np.unique(cls[order], return_index=True, return_counts=True)
    # Sort within each class, matching consecutive pairs and leaving
    # at most one unmatched edge per class on a given pass.
    left = np.flatnonzero(
        ((np.arange(len(rows)) - np.repeat(start, count)) % 2 == 0)
        & (np.arange(len(rows)) + 1 < np.repeat(start + count, count))
    )
    taken = np.zeros(n * n, dtype=bool)
    taken[rows * n + cols] = True
    rng = np.random.default_rng(seed)
    for _ in range(rounds):
        order = np.lexsort((rng.random(len(cols)), cls))
        x = order[left]
        y = order[left + 1]
        p = rows[x] * n + cols[y]
        q = rows[y] * n + cols[x]
        valid = ~(taken[p] | taken[q] | (rows[x] == cols[y]) | (rows[y] == cols[x]))
        x = x[valid]
        y = y[valid]
        p = p[valid]
        q = q[valid]
        if not len(x):
            continue
        _, ix, number = np.unique(np.r_[p, q], return_inverse=True, return_counts=True)
        unique = (number[ix].reshape(2, -1) == 1).all(0)
        x = x[unique]
        y = y[unique]
        taken[rows[x] * n + cols[x]] = False
        taken[rows[y] * n + cols[y]] = False
        taken[p[unique]] = True
        taken[q[unique]] = True
        cols[x], cols[y] = cols[y].copy(), cols[x].copy()
    if not np.array_equal(h[old], h[cols]) or not np.array_equal(
        np.bincount(old, minlength=n), np.bincount(cols, minlength=n)
    ):
        raise AssertionError("Destination distribution changed.")
    result = csr_matrix((g.data.copy(), cols, g.indptr.copy()), shape=g.shape)
    result.sort_indices()
    if np.any(result.diagonal()) or not result.has_canonical_format:
        raise AssertionError("Illegal assigned edge.")
    return result
