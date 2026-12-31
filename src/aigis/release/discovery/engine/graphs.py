"""Sparse target-side graph operators for rolling discovery."""

from __future__ import annotations
from base import SEED as SEED

from base import check
import numpy as np
from scipy import sparse as sp


def degree_permutation(degree, seed):
    rng = np.random.default_rng(seed)
    # Topological relabeling within exact support counts. Unique degrees are fixed.
    order = np.argsort(degree, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(degree[order])) + 1]
    dest = np.arange(len(degree))
    for i, j in zip(starts, np.r_[starts[1:], len(order)]):
        if j - i > 1:
            dest[order[i:j]] = rng.permutation(order[i:j])
    check(np.array_equal(degree, degree[dest]), "Reassigned degree mismatch")
    return dest


def gram(X, w):
    return (X.T @ X.multiply(w[:, None])).tocsr()


def scale(A, v, axis=0):
    return A.multiply(v[:, None] if axis == 0 else v[None, :]).tocsr()


def empty_diagonal(A):
    z = A.tocsr(copy=True)
    z.setdiag(0.0)
    z.eliminate_zeros()
    return z


def trim(K, minimum):
    kept = sp.csr_matrix(np.where(K >= minimum, K, 0.0), dtype=np.float64)
    return empty_diagonal(kept)


def relation_terms(profiles):
    X, w = profiles.X, profiles.weight
    d = np.diff(X.indptr).astype(float)
    count = np.asarray(X.T @ w).ravel()
    inv = np.divide(1.0, count, out=np.zeros_like(count), where=count > 0)
    D = scale(X, 1.0 / np.sqrt(d))
    T = scale(X, np.sqrt(inv), axis=1)
    H = gram(D, w)
    V = gram(T, w)
    # off(D D')D equals D (D' D) - D for every active drug, including
    # repeated profiles. Remove only the query's own unit diagonal.
    L = (D @ H - D).tocsr()
    R = (T @ empty_diagonal(V)).tocsr()
    L.data[np.abs(L.data) < 1.0e-11] = 0.0
    L.eliminate_zeros()
    check(not L.nnz or np.min(L.data) >= 0.0, "Negative graph flow")
    nbi = scale(H, inv)
    return dict(L=L, R=R, T=T, nbi=nbi, count=count, incidence=X)


def weighted_fit(terms, w, Y):
    """Sufficient statistics for uncompressed historical reconstruction."""
    names = list(terms)
    n = len(names)
    K = np.zeros((n, n), float)
    dot = np.zeros(n, float)
    for i, key in enumerate(names):
        z = scale(terms[key], w)
        dot[i] = z.multiply(Y).sum()
        for j in range(i + 1):
            K[i, j] = K[j, i] = z.multiply(terms[names[j]]).sum()
    return K, dot


def simplex(K, b):
    """Globally solve a small nonnegative simplex quadratic by enumerating faces."""
    from itertools import combinations

    n = len(b)
    best = None
    for size in range(1, n + 1):
        for face in combinations(range(n), size):
            idx = np.array(face)
            k = K[np.ix_(idx, idx)]
            scale = max(1.0, np.max(np.abs(k)), np.max(np.abs(b[idx])))
            system = np.ones((size + 1, size + 1))
            system[:-1, :-1] = k / scale
            system[-1, -1] = 0.0
            rhs = np.r_[b[idx] / scale, 1.0]
            candidate = np.linalg.lstsq(system, rhs, rcond=1e-14)[0][:-1]
            if (candidate < -1.0e-9).any() or abs(candidate.sum() - 1.0) > 1.0e-6:
                continue
            v = np.zeros(n)
            v[idx] = np.maximum(candidate, 0.0)
            v /= v.sum()
            loss = v @ K @ v / 2 - b @ v
            if best is None or loss < best[0]:
                best = (float(loss), v)
    check(best is not None, "No simplex solution")
    return best[1]
