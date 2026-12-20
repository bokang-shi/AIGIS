"""Role of consensus and selectivity within recipient families.

Members with no compatible family neighbour are unchanged. Only the
representation of same-status, unmeasured proteins enters the graph.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix, diags


def unobserved_domain_mean(membership, group, *, shuffle=None):
    m = csr_matrix(membership, dtype=np.float32)
    g = np.asarray(group)
    if (
        g.shape != (m.shape[0],)
        or not np.isin(g, [0, 1, 2]).all()
        or (m.data < 0.0).any()
    ):
        raise ValueError("Invalid protein-by-family or group array")
    a = (m @ m.T).tocoo()
    mask = (a.row != a.col) & (g[a.row] != 2) & (g[a.row] == g[a.col]) & (a.data > 0.0)
    j = np.arange(len(g))
    if shuffle is not None:
        rng = np.random.default_rng(shuffle)
        for k in (0, 1):
            rows = j[g == k]
            j[g == k] = rng.permutation(rows)
    r, c = j[a.row[mask]], j[a.col[mask]]
    p = csr_matrix((np.ones(len(r), "f"), (r, c)), shape=a.shape)
    degree = p.getnnz(1)
    m = p + diags((degree == 0).astype("f"))
    return (diags(1.0 / np.maximum(degree.astype("f"), 1.0)) @ m).tocsr()
