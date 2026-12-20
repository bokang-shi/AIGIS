"""Target-to-target transfer with a disjoint evidence channel.

A chemical neighbour that was measured at the requested receptor is
excluded entirely from this relay. Its direct measurements remain available
to the local chemical model. During fitting, reference-only joint responses
and independent protein attributes define separate relation matrices.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix


def binary(a):
    x = csr_matrix(a, dtype=np.float32, copy=True)
    x.eliminate_zeros()
    x.sort_indices()
    if not (x.data == 1).all():
        raise ValueError("Expected binary measurements.")
    return x


def incidence(positive, weak):
    a, b = binary(positive), binary(weak)
    if a.shape != b.shape or a.multiply(b).nnz:
        raise ValueError("Active and weak labels must be mutually exclusive.")
    return a, b, a + b


def top_graph(v, k):
    """Retain the nearest k distinct protein destinations per source."""
    v = np.array(v, dtype=np.float32, copy=True)
    n = len(v)
    if v.shape != (n, n) or not np.isfinite(v).all() or k <= 0:
        raise ValueError("Invalid relation matrix.")
    np.fill_diagonal(v, 0.0)
    width = min(n, k)
    # Stable ties are important for families that contain identical domains.
    dst = np.argsort(-np.abs(v), axis=1, kind="stable")[:, :width]
    data = np.take_along_axis(v, dst, axis=1)
    x = csr_matrix((data.ravel(), dst.ravel(), np.arange(n + 1) * width), shape=(n, n))
    x.eliminate_zeros()
    x.sort_indices()
    return x


def co_profiles(a, b, *, k=24, shrinkage=8.0):
    """Co-observation, co-activity, and response conditional on both measured.

    The third graph uses the phi coefficient of the four measured response
    combinations, shrunk towards independence with a fixed effective count.
    There is no association signal when either protein never changes state.
    """
    if shrinkage <= 0:
        raise ValueError("Positive regularisation required.")
    a, b, _ = incidence(a, b)
    pp = (a.T @ a).toarray()
    nw = (b.T @ b).toarray()
    pn = (a.T @ b).toarray()
    count = pp + nw + pn + pn.T

    def cosine(x):
        scale = np.sqrt(np.maximum(1.0, x.diagonal()))
        return x / scale[:, None] / scale[None, :]

    observation = top_graph(cosine(count), k)
    active = top_graph(cosine(pp), k)
    marginal = (pp + pn) * (nw + pn.T)
    denom = np.sqrt(np.maximum(1.0, marginal * marginal.T))
    phi = (pp * nw - pn * pn.T) / denom
    phi *= count / (count + shrinkage)
    return observation, active, top_graph(phi, k)


def protein_profiles(seq, esm, domain, function, pathway, physical, *, k=24):
    """Two disjoint families of protein descriptors, no activity labels."""
    sequence = np.clip(np.asarray(seq), 0.0, 1.0)
    embedding = np.clip(np.asarray(esm), 0.0, 1.0)
    codes = (
        0.35 * np.sqrt(sequence) + 0.4 * embedding**3 + 0.25 * np.clip(domain, 0.0, 1.0)
    )
    annotations = (
        0.45 * np.clip(function, 0.0, 1.0)
        + 0.35 * np.clip(pathway, 0.0, 1.0)
        + 0.2 * np.clip(physical, 0.0, 1.0)
    )
    return top_graph(codes, k), top_graph(annotations, k)


def donor_weights(index, sim, degree, *, temperature=15.0):
    """One vote per historical ligand even if retrieved by two searches."""
    index = np.asarray(index)
    s = np.asarray(sim, dtype="f")
    size = np.asarray(degree, dtype="f")
    if (
        s.shape != index.shape
        or s.ndim != 2
        or index.min() < 0
        or index.max() >= len(size)
    ):
        raise ValueError("Unaligned query and neighbour arrays.")
    ix = np.argsort(index, kind="stable", axis=1)
    r = np.take_along_axis(index, ix, 1)
    v = np.take_along_axis(s, ix, 1)
    if not np.isfinite(v).all() or (size[r] <= 0.0).any():
        raise ValueError("A neighbour has no evidence.")
    repeated = np.column_stack([np.zeros(len(r), bool), r[:, 1:] == r[:, :-1]])
    w = np.exp(temperature * (v - v.max(1, keepdims=True))) / np.sqrt(size[r])
    w[repeated] = 0.0
    w /= w.sum(1, keepdims=True)
    result = csr_matrix(
        (w.ravel(), r.ravel(), np.arange(len(r) + 1) * r.shape[1]),
        shape=(len(r), len(size)),
    )
    result.eliminate_zeros()
    return result


def direct_removal(signal, observed, graph, *, step=16384):
    """Compute (signal @ graph) intersect observed, without a dense donor bank."""
    # G has zero diagonal. A singleton never transfers to its own target.
    x = observed.astype("f", copy=True)
    x.data[:] = 0.0
    rows = np.flatnonzero(np.diff(observed.indptr) > 1)
    for i in range(0, len(rows), step):
        r = rows[i : i + step]
        pred = signal[r] @ graph
        col = observed[r]
        count = np.diff(col.indptr)
        ids = np.repeat(np.arange(len(r)), count)
        dest = col.indptr[:-1] - observed.indptr[r]
        values = np.asarray(pred[ids, col.indices]).ravel()
        x.data[np.arange(len(ids)) - dest[ids]] = values
    x.eliminate_zeros()
    return x


@dataclass
class Relay:
    names: tuple
    graphs: tuple
    removed: tuple

    @classmethod
    def fit(cls, active, weak, graphs):
        a, b, o = incidence(active, weak)
        names = tuple(graphs)
        parts = []
        corrections = []
        for name in names:
            g = csr_matrix(graphs[name], dtype="f")
            if g.shape != (a.shape[1], a.shape[1]) or np.any(g.diagonal()):
                raise ValueError("Use zero-diagonal protein graphs.")
            parts.append(g)
            corrections.append((direct_removal(a, o, g), direct_removal(b, o, g)))
        return cls(names, tuple(parts), tuple(corrections))

    def score(self, weights, positive, weak, names=None, *, disjoint=True):
        """Yield sparse query × target positive and weak transferred mass."""
        activity = weights @ positive
        inactive = weights @ weak
        for tag, g, (da, db) in zip(self.names, self.graphs, self.removed):
            if names is not None and tag not in names:
                continue
            pa, pb = activity @ g, inactive @ g
            if disjoint:
                pa -= weights @ da
                pb -= weights @ db
            yield tag, pa, pb
