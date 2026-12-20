"""Training-only blocked episodes and kernel recipes for joint prediction."""

from __future__ import annotations

import numpy as np


def episodes(chemical_cluster, receptor_cluster, *, seed=6243, groups=3):
    """Yield (reference, query) indices on aligned observation-level groups.

    Either axis alone causes exclusion from the reference. Only their
    intersection is scored. A pair belongs to exactly one scoring episode.
    """
    d, t = np.asarray(chemical_cluster), np.asarray(receptor_cluster)
    if d.shape != t.shape or d.ndim != 1 or groups < 2:
        raise ValueError("Aligned vectors and at least two groups are required")
    rng = np.random.default_rng(seed)

    def assign(v):
        values, inverse = np.unique(v, return_inverse=True)
        if len(values) < groups:
            raise ValueError("Insufficient clusters")
        return (rng.permutation(len(values)) % groups)[inverse.reshape(-1)]

    outer, inner = assign(d), assign(t)
    for i in range(groups):
        for j in range(groups):
            test = (outer == i) & (inner == j)
            train = (outer != i) & (inner != j)
            if not test.any() or not train.any():
                raise ValueError("Empty episode, use a larger reference")
            yield np.flatnonzero(train), np.flatnonzero(test)


def _unit(v):
    return v / np.linalg.norm(v, axis=1, keepdims=True).clip(1e-7)


def chemical_kernel(
    five, maccs, properties, autocorrelation, charge, graph, *, block=192
):
    """Combine reference and cross similarities for a training episode.

    five and maccs have shape [entities, references]. The first reference
    rows index the same entities as the columns. The remaining inputs have
    one row per entity. graph contains three embeddings per molecule. The
    other inputs are 2D descriptor arrays. Fit normalisation only on the
    training prefix. Return (kernel, fingerprint part), both for all rows.
    """
    five, maccs = np.asarray(five), np.asarray(maccs)
    if five.ndim != 2 or maccs.shape != five.shape or block < 1:
        raise ValueError("Expected two matrices and a positive block size")
    total, n = five.shape
    if n < 2 or total < n or np.shape(graph)[:2] != (total, 3) or np.ndim(graph) != 3:
        raise ValueError("Invalid reference or graph axes")
    result = np.zeros((total, n), np.float32)
    result += (0.48 * 0.77 * 0.64) * five
    result += (0.48 * 0.23 * 0.44) * maccs
    fp = result.copy()

    def sections():
        return (slice(i, i + block) for i in range(0, total, block))

    for features, weight, bandwidth, cap in (
        (properties, 0.48 * 0.23 * 0.56, 28.0, 6.0),
        (autocorrelation, 0.40, None, 5.0),
        (charge, 0.12, None, 5.0),
    ):
        x = np.asarray(features, float)
        if x.ndim != 2 or len(x) != total or not x.shape[1]:
            raise ValueError("Expected a descriptor matrix per view")
        if bandwidth and x.shape[1] != 14:
            raise ValueError("Expected fourteen molecular properties")
        h = ((x - x[:n].mean(0)) / x[:n].std(0).clip(1e-4)).clip(-cap, cap)
        h = h.astype(np.float32)
        norm = (h * h).sum(1)
        for part in sections():
            dist = norm[part, None] + norm[None, :n] - 2 * (h[part] @ h[:n].T)
            result[part] += weight * np.exp(
                dist.clip(0.0) * (-1.0 / (bandwidth or h.shape[1]))
            )
    graph = np.asarray(graph, np.float32)
    for j, weight in enumerate((0.27, 0.52, 0.21)):
        g = _unit(graph[:, j])
        g = _unit(g - g[:n].mean(0))
        for part in sections():
            result[part] += (0.48 * 0.77 * 0.36 * weight) * (g[part] @ g[:n].T)
    return result, fp


def receptor_kernel(positional, curvature):
    """Blend positional and curvature-based protein similarity matrices."""
    x, y = np.asarray(positional), np.asarray(curvature)
    if x.ndim != 2 or x.shape != y.shape:
        raise ValueError("Mismatched protein kernels")
    return 0.35 * y + 0.65 * x


def ligand_views(five, graph0, graph1, graph2, paths, maccs, pharmacophore):
    """Compose four ligand moment views from seven pairwise similarities."""
    return np.stack(
        (
            five,
            0.27 * graph0 + 0.52 * graph1 + 0.21 * graph2,
            paths,
            0.5 * maccs + 0.5 * pharmacophore,
        ),
        axis=2,
    ).astype(np.float32)


def protein_views(tripeptides, kernel, alignment, query_self, reference_self):
    """Prepare four receptor views. The second channel is deliberately unused."""
    raw = np.asarray(alignment)
    q, r = np.asarray(query_self), np.asarray(reference_self)
    if q.ndim != 1 or r.ndim != 1 or raw.shape != (len(q), len(r)):
        raise ValueError("Invalid alignment or self scores")
    score = (
        raw / np.sqrt(q.clip(0.001))[:, None] / np.sqrt(r.clip(0.001))[None, :]
    ).clip(0.0, 1.0)
    return np.stack((tripeptides, np.zeros_like(raw), kernel, score), axis=2).astype(
        np.float32
    )
