"""Predict measured choice from exactly margin-free alternating paths.

The signs of training observations orient a bipartite graph. A label is
mutable conditional on both sets of positive counts iff the edge belongs
to a nontrivial strongly connected component. Only these edges are used.
"""

from collections import deque

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components


def oriented(drug, target, y):
    a = np.asarray(drug)
    b = np.asarray(target)
    y = np.asarray(y)
    if y.ndim != 1 or a.shape != b.shape or y.shape != a.shape or not len(a):
        raise ValueError("Expected equally long nonempty vectors")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Labels must be binary")
    d = np.unique(a, return_inverse=True)[1].reshape(-1)
    t = np.unique(b, return_inverse=True)[1].reshape(-1) + int(d.max()) + 1
    n = t.max() + 1
    if len(np.unique(d * n + t)) != len(d):
        raise ValueError("Resolve repeated pairs first")
    source, dest = np.where(y, d, t), np.where(y, t, d)
    h = coo_matrix((np.ones(len(d), dtype="i"), (source, dest)), shape=(n, n))
    groups = connected_components(h, directed=True, connection="strong")[1]
    return d, t, groups[d] == groups[t]


def basis(left, right):
    """Unsigned-incidence null basis, one chord per column, sparse tree paths."""
    a = np.asarray(left)
    b = np.asarray(right)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("Mismatched bipartite edges")
    m = len(a)
    if not m:
        return csr_matrix((0, 0), dtype="f")
    if np.intersect1d(a, b).size:
        raise ValueError("Vertex labels must be disjoint")
    vertices, id0 = np.unique(np.r_[a, b], return_inverse=True)
    a, b = np.split(id0.reshape(-1), 2)
    n = len(vertices)
    neighbors = [[] for _ in range(n)]
    for k, (u, v) in enumerate(zip(a, b)):
        neighbors[u].append((v, k))
        neighbors[v].append((u, k))
    parent = np.full(n, -1, int)
    edge = np.full(n, -1, int)
    tree = np.zeros(m, bool)
    depth = np.zeros(n, int)
    for u in sorted(range(n), key=lambda j: -len(neighbors[j])):
        if parent[u] >= 0:
            continue
        parent[u] = u
        queue = deque([u])
        while queue:
            k = queue.popleft()
            for v, e in neighbors[k]:
                if parent[v] < 0:
                    parent[v] = k
                    edge[v] = e
                    tree[e] = True
                    depth[v] = depth[k] + 1
                    queue.append(v)
    ix = []
    val = []
    ends = [0]
    for k in np.flatnonzero(~tree):
        u, v = a[k], b[k]
        ix.append(k)
        val.append(1.0)
        s = t = -1.0
        while u != v:
            if depth[u] >= depth[v]:
                ix.append(edge[u])
                val.append(s)
                u = parent[u]
                s = -s
            else:
                ix.append(edge[v])
                val.append(t)
                v = parent[v]
                t = -t
        assert s == -t
        ends.append(len(ix))
    return csr_matrix(
        (np.asarray(val, "f"), ix, ends), shape=(len(ends) - 1, m)
    ).T.tocsr()


def solve(N, gram, query, labels, ridge=0.5, batch=256):
    """Constrained ridge. Each reference vertex receives zero total coefficient.

    Returns predictions and a conditional sensitivity to iid label perturbations.
    No other query rows are used to score a pair. Gram is the pairwise kernel.
    """
    if ridge <= 0:
        raise ValueError("Ridge must be positive")
    Y = np.asarray(labels)
    if Y.ndim == 1:
        Y = Y[:, None]
    if len(gram) != len(Y) or N.shape[0] != len(Y) or query.shape[1] != len(Y):
        raise ValueError("Inconsistent kernels")
    if not N.shape[1]:
        return (
            np.zeros((len(query), Y.shape[1])),
            np.zeros(len(query)),
            np.zeros_like(Y),
        )
    A = N.T @ gram
    G = (N.T @ A.T) + ridge * (N.T @ N).toarray()
    L = cho_factor((G + G.T) * 0.5, lower=True, check_finite=False)
    rhs = np.array(N.T @ Y, dtype=gram.dtype)
    theta = cho_solve(L, rhs, check_finite=False)
    weights = N @ theta
    pred = query @ weights
    var = np.empty(len(query))
    for i in range(0, len(var), batch):
        xy = N.T @ query[i : i + batch].T
        w = N @ cho_solve(L, xy, check_finite=False)
        var[i : i + batch] = np.einsum("ij,ij->j", w, w)
    return pred, np.sqrt(np.maximum(0.0, var)), weights
