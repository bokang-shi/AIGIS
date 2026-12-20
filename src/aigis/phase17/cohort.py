"""Same-submission molecular transport on the actual held-out query pools."""

import numpy as np
from scipy.linalg.lapack import spotrf, spotri
from scipy.sparse import csr_matrix
from scipy.special import softmax


def similarity(*, hidden, graph, language, packed, baselines):
    """Mix normalised graph, sequence, fingerprint and neural representations."""
    n = len(hidden)
    if packed.shape != (n, 5, 256) or hidden.shape[1] != 4:
        raise ValueError("Expected four molecular encodings and five fingerprints")
    z = np.zeros((n, n), "f")

    def accumulate(features, weight):
        x = np.asarray(features, dtype=np.float32)
        x = x / np.linalg.norm(x, axis=1, keepdims=True).clip(min=1.0e-6)
        z[:] += weight * (x @ x.T)

    for j, c in enumerate([0.08, 0.04, 0.14, 0.09]):
        h = hidden[:, j].astype("f")
        accumulate(h - h.mean(0), c)
    mu, offset, sd = baselines
    accumulate((graph - mu) * np.any(graph != 0, axis=1)[:, None], 0.22)
    accumulate(
        ((language - offset) / sd).clip(-5.0, 5.0)
        * np.any(language != 0, axis=1)[:, None],
        0.13,
    )
    for j, w in enumerate([0.38, 0.20, 0.18, 0.14, 0.10]):
        accumulate(np.unpackbits(packed[:, j], axis=1), w * 0.3)
    np.fill_diagonal(z, z.diagonal() + 0.005)
    scale = 1.0 / np.sqrt(z.diagonal())
    z *= scale[None, :]
    z *= scale[:, None]
    z = 0.60 * z + 0.40 * z**2
    return z


def routes(gram, equivalence, regularizer=0.28, k=80):
    """Positive precision contributions and wider molecular context, excluding self."""
    n = len(gram)
    if n < 2 or gram.shape != (n, n) or regularizer <= 0 or k <= 0:
        raise ValueError("Use a nontrivial series and positive regularization")
    z = gram.copy(order="F")
    np.fill_diagonal(z, 1.0 + regularizer)
    L, code = spotrf(z, lower=1, clean=0, overwrite_a=1)
    if code:
        raise ArithmeticError("Regularized similarity must be positive definite")
    p, code = spotri(L, lower=1, overwrite_c=1)
    if code:
        raise ArithmeticError("Unstable molecular precision")
    diag = p.diagonal().copy()
    reliability = ((1.0 + regularizer - 1.0 / diag) / 0.94).clip(0.0, 1.0)
    width = min(n - 1, k)
    quick_i = []
    quick_v = []
    wide_i = []
    wide_v = []
    for start in range(0, n, 384):
        r = np.arange(start, min(n, start + 384))
        match = equivalence[r, None] == equivalence[None, :]
        direct = np.where(match, -1.0e4, gram[r])
        precision = np.where(np.arange(n)[None, :] <= r[:, None], p[r], p[:, r].T)
        local = np.where(match, 0.0, (-precision / diag[r, None]).clip(min=0))

        def select(arr):
            j = np.argpartition(-arr, width - 1, 1)[:, :width]
            return j, np.take_along_axis(arr, j, axis=1)

        j, m = select(local)
        quick_i.append(j)
        quick_v.append(m / np.maximum(m.sum(1, keepdims=True), 1.0e-8))
        j, m = select(direct)
        wide_i.append(j)
        wide_v.append(softmax(4 * m, axis=1) * (m > -1.0e3))
    return (
        np.vstack(quick_i),
        np.vstack(quick_v),
        np.vstack(wide_i),
        np.vstack(wide_v),
        reliability,
    )


def operators(parts, ids, arrays, ref):
    """Build two sparse operators with no edges across submission or bank."""
    n = len(ids)
    if len(parts) != n:
        raise ValueError("Missing submission membership")
    row = []
    cols = []
    scores = []
    broad = []
    large = []
    v = np.zeros(n, "f")
    for block in np.unique(parts):
        q = np.flatnonzero(parts == block)
        if len(q) < 2:
            continue
        idx = np.unique(ids[q])
        if len(idx) != 1:
            raise ValueError("One reference bank per submission")
        z = similarity(**{k: a[q] for k, a in arrays.items()}, baselines=ref[idx[0]])
        _, equiv = np.unique(arrays["packed"][q, 0], axis=0, return_inverse=True)
        i, a, j, b, c = routes(z, equiv.ravel())
        row.append(np.repeat(q, i.shape[1]))
        cols.append(q[i].ravel())
        scores.append(a.ravel())
        broad.append(q[j].ravel())
        large.append(b.ravel())
        v[q] = c
    if not row:
        return csr_matrix((n, n), dtype="f"), csr_matrix((n, n), dtype="f"), v

    def matrix(col, s):
        op = csr_matrix(
            (np.concatenate(s), (np.concatenate(row), np.concatenate(col))),
            shape=(n, n),
        )
        op.eliminate_zeros()
        return op

    return matrix(cols, scores), matrix(broad, large), v


def sparse_fields(ids, values, targets):
    """Lift nominated probabilities onto the common protein axis without padding."""
    idx = np.asarray(ids)
    values = np.asarray(values, dtype=np.float32)
    if idx.ndim != 2 or idx.shape != values.shape or idx.dtype.kind not in "iu":
        raise ValueError("Expected integer targets and matching values")
    if targets < 1 or np.any(idx >= targets) or np.any(idx < -1):
        raise ValueError("Invalid protein index")
    q, j = np.nonzero(idx >= 0)
    if not np.isfinite(values[q, j]).all() or (values[q, j] < 0).any():
        raise ValueError("Expected nonnegative finite evidence")
    z = csr_matrix((values[q, j], (q, idx[q, j])), shape=(len(idx), targets))
    if z.nnz != len(q):
        raise ValueError("Duplicate protein in one candidate list")
    z.eliminate_zeros()
    return z


def discrepancy(
    ids,
    local,
    wider,
    molecule,
    summary,
    trust,
    strength,
    coverage,
    reliability,
    chunk=672,
):
    """Contrast two estimates after removing shared drift across a query library.

    local and wider are row-normalised sparse operators on the same submission.
    molecule is the mean neural probability mass on molecular proposals.
    summary is the softmax of 0.85 times the original witness ordering logits.
    Both fields must have the same columns, including proteins absent in some rows.
    The returned increment has one entry per nominated protein. Scale it before
    adding it to both admission and ordering, before quantitative refinement.
    """
    n = len(ids)
    if (
        local.shape != (n, n)
        or wider.shape != (n, n)
        or molecule.shape != summary.shape
        or len(ids) != molecule.shape[0]
    ):
        raise ValueError("Operators and candidate fields must have matching rows")
    if (
        ids.ndim != 2
        or ids.dtype.kind not in "iu"
        or np.any(ids >= molecule.shape[1])
        or np.any(ids < -1)
    ):
        raise ValueError("Invalid candidate axis")
    if chunk < 1:
        raise ValueError("Chunk size must be positive")
    if local.diagonal().any() or wider.diagonal().any():
        raise ValueError("A query cannot act as its own neighbour")
    t, s, c, r = (
        np.asarray(x, dtype=np.float32)
        for x in (trust, strength, coverage, reliability)
    )
    if any(
        x.shape != (n,) or not np.isfinite(x).all() or (x < 0.0).any()
        for x in (t, s, c, r)
    ):
        raise ValueError("One nonnegative confidence per molecule is required")
    weights = (t * s * (0.55 + 0.45 * c) * r**0.35)[:, None]

    def estimate(op, vals):
        out = np.empty(ids.shape, "f")
        for i in range(0, n, chunk):
            sl = slice(i, i + chunk)
            out[sl] = np.take_along_axis(
                (op[sl] @ vals).toarray(), ids[sl].clip(min=0), 1
            )
        return np.log1p(45.0 * np.maximum(out, 0.0))

    chem = estimate(local, molecule) - estimate(wider, molecule)
    base = estimate(local, summary) - estimate(wider, summary)
    return np.where(ids >= 0, weights * (chem - base), 0.0)
