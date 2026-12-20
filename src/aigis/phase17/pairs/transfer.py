"""Compact interface for moment-based joint molecular and receptor transfer.

Reference axes index distinct training entities. All columns of either
similarity array are reference entities. The query rows need not be unique.
"""

from __future__ import annotations

import ctypes

import numpy as np

from .moments import neighbourhood_moments


def _views(m):
    scale = np.std(m, axis=1, keepdims=True).clip(min=1.0e-4)
    v = ((m - np.mean(m, axis=1, keepdims=True)) / scale).clip(-4.0, 4.0)
    s = np.exp(v * 0.62)
    return np.concatenate((s, s**3), axis=-1)


def _native(fn, d, p, a, b, y, w, threads):
    if d.shape[2] != 4 or p.shape[2] != 4:
        raise ValueError("Native routine requires four views on each axis")
    c, v = ctypes.c_int, ctypes.c_void_p
    lib = ctypes.CDLL(str(fn))
    f = lib.joint_moments
    f.argtypes = [v, v, c, c, v, v, c, c, v, v, c, c, v, c, v, c, v, v, c]
    f.restype = None
    n = len(d)
    q = np.arange(n, dtype=np.int32)
    r = np.arange(d.shape[1], dtype=np.int32)
    s = np.arange(p.shape[1], dtype=np.int32)
    advance = np.column_stack((q, q))
    pairs = np.column_stack((a, b)).astype(np.int32)
    D = np.ascontiguousarray(d, dtype=np.float32)
    P = np.ascontiguousarray(p, dtype=np.float32)
    data = np.empty((2, n, 80), np.float32)
    for sign in (0, 1):
        mask = y == sign
        index = np.ascontiguousarray(pairs[mask])
        weight = np.ascontiguousarray(w[mask] / w[mask].sum(), np.float32)
        f(
            D.ctypes.data,
            P.ctypes.data,
            len(r),
            len(s),
            q.ctypes.data,
            q.ctypes.data,
            n,
            n,
            r.ctypes.data,
            s.ctypes.data,
            len(r),
            len(s),
            advance.ctypes.data,
            n,
            index.ctypes.data,
            len(index),
            weight.ctypes.data,
            data[sign].ctypes.data,
            int(threads),
        )
    return data.transpose(1, 0, 2)


def pair_moments(
    drug_similarity,
    receptor_similarity,
    d,
    t,
    outcomes,
    *,
    power=0.42,
    native=None,
    threads=1,
    batch=32,
):
    """Return weighted moments for paired donors.

    Similarity tensors have shape [queries, distinct_reference_entities, views].
    d, t and outcomes each contain one value per observed reference pair, with
    d and t contiguous column indices into the two similarity tensors. Both
    response classes must occur in the reference set. The optional compiled
    C++ library accelerates the four-view case.
    """
    x, z = np.asarray(drug_similarity), np.asarray(receptor_similarity)
    if x.ndim != 3 or z.ndim != 3 or len(x) != len(z) or not len(x):
        raise ValueError("Expected two aligned query tensors")
    if not np.isfinite(x).all() or not np.isfinite(z).all():
        raise ValueError("Invalid similarities")
    a, b, y = (np.asarray(j) for j in (d, t, outcomes))
    if (
        a.ndim != 1
        or a.shape != b.shape
        or a.shape != y.shape
        or set(y.tolist()) != {0, 1}
    ):
        raise ValueError("Mismatched rows or missing response class")
    for ix, view in ((a, x), (b, z)):
        if not np.issubdtype(ix.dtype, np.integer) or not np.array_equal(
            np.unique(ix), np.arange(view.shape[1])
        ):
            raise ValueError("Reference IDs must cover the reference columns exactly")
    if min(batch, threads) < 1 or not np.isfinite(power) or power < 0:
        raise ValueError("Invalid execution or degree parameters")
    wt = ((np.bincount(a)[a] + 2.0) * (np.bincount(b)[b] + 2.0)) ** (-power)
    if wt.min() <= 0:
        raise ValueError("No reference mass")
    result = []
    for j in range(0, len(x), batch):
        i = slice(j, j + batch)
        if native:
            m = _native(native, x[i], z[i], a, b, y, wt, threads)
        else:
            m = neighbourhood_moments(
                _views(x[i].astype(float))[:, a],
                _views(z[i].astype(float))[:, b],
                y,
                wt,
            )
        result.append(m)
    return np.concatenate(result)
