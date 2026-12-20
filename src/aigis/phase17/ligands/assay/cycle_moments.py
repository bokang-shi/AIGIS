"""Sparse transfer of double-centred responses from an earlier registry."""

from __future__ import annotations

import ctypes as ct

import numpy as np
from scipy.sparse import csr_matrix

from .whole_dose import POPCOUNT, packed


def _integer(a, n, limit):
    if (
        a.ndim != 1
        or len(a) != n
        or a.dtype.kind not in "iu"
        or a.min() < 0
        or a.max() >= limit
    ):
        raise ValueError("Out of range or non-integral index")


class MomentBank:
    """Accumulate mean Dice to powers 8 and 24 on weighted donor features."""

    def __init__(self, path, fingerprints, owner, group, target, values, n_targets):
        self.data = packed(fingerprints)
        n = len(owner)
        if not n or not 0 < n_targets < 2**31 or max(n, len(self.data)) >= 2**31:
            raise ValueError("Expected a finite donor panel")
        _integer(owner, n, len(self.data))
        _integer(group, n, n)
        _integer(target, n, n_targets)
        a = np.asarray(values, dtype="f")
        if (
            a.ndim != 2
            or len(a) != n
            or not 0 < a.shape[1] <= 64
            or not np.isfinite(a).all()
        ):
            raise ValueError("One row of finite weights per reference edge is required")
        order = np.lexsort((owner, target))
        self.pointer = np.r_[
            0, np.cumsum(np.bincount(target.astype("i4"), minlength=n_targets))
        ].astype("i4")
        self.owner = np.ascontiguousarray(owner[order], "u4")
        self.group = np.ascontiguousarray(group[order], "u4")
        self.values = np.ascontiguousarray(a[order])
        self.n_blocks = 1 + int(group.max())
        self.length = np.empty((len(self.data), 5), "u2")
        for lo in range(0, len(self.data), 4096):
            sl = slice(lo, lo + 4096)
            self.length[sl] = POPCOUNT[self.data[sl]].sum(2, dtype="u2")
        self.library = ct.CDLL(str(path))
        self.call = self.library.dose_moments
        self.call.argtypes = [ct.c_int] * 4 + [ct.c_void_p] * 12
        self.call.restype = ct.c_int

    def __call__(self, structure, query, target, *, exclude=None, threads=1):
        """The optional Boolean mask forbids whole studies for each query."""
        fp = packed(structure)
        n = len(query)
        if not 0 < n < 2**31 or not 0 < threads <= 256 or len(fp) >= 2**31:
            raise ValueError("Check request size and workers")
        _integer(query, n, len(fp))
        _integer(target, n, len(self.pointer) - 1)
        sort = np.argsort(query, kind="stable")
        row = np.ascontiguousarray(query[sort], "i4")
        col = np.ascontiguousarray(target[sort], "i4")
        ban = np.zeros(len(fp) + 1, "i4")
        omit = np.zeros(1, "i4")
        g = 0
        if exclude is not None:
            mask = csr_matrix(exclude, dtype=bool, copy=True)
            if mask.shape != (len(fp), self.n_blocks) or mask.nnz >= 2**31:
                raise ValueError("Wrong exclusion grid")
            mask.check_format(full_check=True)
            mask.eliminate_zeros()
            if mask.nnz:
                g = self.n_blocks
                ban = np.ascontiguousarray(mask.indptr, "i4")
                omit = np.ascontiguousarray(mask.indices, "i4")
        out = np.empty((n, 2, self.values.shape[1]), "f")
        code = self.call(
            n,
            out.shape[-1],
            threads,
            g,
            *(
                x.ctypes.data
                for x in (
                    self.data,
                    self.length,
                    self.pointer,
                    self.owner,
                    self.group,
                    self.values,
                    fp,
                    row,
                    col,
                    ban,
                    omit,
                    out,
                )
            ),
        )
        if code or not np.isfinite(out).all():
            raise ArithmeticError("Invalid native result")
        return out[np.argsort(sort)]
