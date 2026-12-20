"""Local kernel interpolation on observed molecules, without assuming negatives."""

from __future__ import annotations

import ctypes as ct

import numpy as np
from scipy.linalg.lapack import sposv

POWERS = (2, 8)
RIDGE = (0.12, 0.08)


class Gram:
    def __init__(self, library, threads=1):
        self.fn = ct.CDLL(str(library)).gram17
        self.fn.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int, ct.c_int]
        self.fn.restype = ct.c_int
        self.threads = int(threads)

    def __call__(self, bits):
        x = np.asarray(bits)
        if x.ndim != 4 or x.shape[-2:] != (5, 256) or x.dtype != np.uint8:
            raise ValueError("Expected packed bytes with five 2048-bit views.")
        x = np.require(x, requirements=["A", "C"])
        y = np.empty((len(x), x.shape[1], x.shape[1]), np.float32)
        if self.fn(x.ctypes.data, y.ctypes.data, *x.shape[:2], self.threads):
            raise ValueError("Invalid Gram dimensions.")
        return y


def unique(index):
    """Give duplicated molecules one unit of support even across retrieval lists."""
    order = np.argsort(index, axis=1, kind="stable")
    x = np.take_along_axis(index, order, axis=1)
    keep = np.empty_like(index, dtype=bool)
    keep[np.arange(len(x))[:, None], order] = np.column_stack(
        [np.ones(len(x), bool), x[:, 1:] != x[:, :-1]]
    )
    return keep


def weights(gram, keep, *, diagonal=False):
    """For each kernel, return the regularised dual and the posterior variance."""
    n, d, _ = gram.shape
    if gram.shape != (n, d, d) or keep.shape != (n, d - 1) or not np.isfinite(gram).all():
        raise ValueError("Unexpected Gram shape or invalid entries.")
    out = np.zeros((n, d - 1, len(POWERS)), "f")
    residual = np.empty((n, len(POWERS)), "f")
    for i, g in enumerate(gram):
        ix = np.flatnonzero(keep[i]) + 1
        if not len(ix):
            raise ValueError("No usable donor for a query.")
        src = g[np.ix_(ix, ix)]
        sim = g[0, ix]
        for j, (power, tau) in enumerate(zip(POWERS, RIDGE)):
            y = sim**power
            if diagonal:
                z = y / (np.diag(src) ** power + tau)
            else:
                K = np.array(src**power, dtype="f", order="F")
                K.flat[:: len(y) + 1] += tau
                _, z, info = sposv(K, y, lower=1, overwrite_a=1, overwrite_b=0)
                if info:
                    raise FloatingPointError("Kernel regularisation failure.")
            out[i, ix - 1, j] = z
            residual[i, j] = g[0, 0] ** power - y @ z
    return out, residual


def evidence(incidence, weights, degree):
    """Signed evidence, effective support, strongest donor and degree-corrected mass."""
    y = np.asarray(incidence, dtype="f")
    if y.ndim != 3 or y.shape[:2] != weights.shape[:2] or degree.shape != y.shape[:2]:
        raise ValueError("Expected aligned witness incidences and scores.")
    all_fields = []
    for i in range(weights.shape[-1]):
        v = weights[:, :, i]
        pos = np.maximum(v, 0.0)
        neg = np.maximum(-v, 0.0)
        from_pos = np.einsum("nr,nrt->nt", pos, y)
        from_neg = np.einsum("nr,nrt->nt", neg, y)
        fq = 1.0 / np.sqrt(degree.astype("f").clip(1))
        adjusted = np.einsum("nr,nrt->nt", v * fq, y)
        peak = (pos[:, :, None] * y).max(1)
        breadth = (from_pos**2) / np.maximum(1.0e-9, np.einsum("nr,nrt->nt", pos**2, y))
        all_fields.extend([from_pos - from_neg, from_pos, from_neg, adjusted, peak, breadth])
    return np.stack(all_fields, axis=-1).astype("f")
