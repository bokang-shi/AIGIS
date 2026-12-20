"""Apply exact per-query source exclusions during molecular dose retrieval."""

from __future__ import annotations

import ctypes as ct

import numpy as np
from scipy.sparse import csr_matrix

from .whole_dose import CATEGORIES, AllDoses, packed


def blocked_sources(query_studies, donor_studies):
    """Return a Boolean CSR query-by-training-ligand mask for common studies."""
    if query_studies.shape[1] != donor_studies.shape[1]:
        raise ValueError("Study axes differ")
    return (query_studies.astype(bool) @ donor_studies.astype(bool).T).tocsr()


class BlockedDoses(AllDoses):
    def __call__(self, query, rows, targets, *, exclude=None, threads=1):
        """Exclusions have shape (n_queries, n_donors), in input order."""
        if exclude is None:
            return super().__call__(query, rows, targets, threads=threads)
        x = packed(query)
        if not (rows.ndim == 1 and rows.shape == targets.shape and len(rows)):
            raise ValueError("Expected two non-empty index arrays")
        if rows.dtype.kind not in "iu" or targets.dtype.kind not in "iu":
            raise ValueError("Integer indices required")
        if (
            rows.min() < 0
            or rows.max() >= len(x)
            or targets.min() < 0
            or targets.max() >= self.n_targets
        ):
            raise ValueError("Invalid coordinate")
        mask = csr_matrix(exclude, dtype=bool, copy=True)
        if mask.shape != (len(x), len(self.reference)):
            raise ValueError("Eligibility dimensions")
        mask.check_format(full_check=True)
        mask.eliminate_zeros()
        if not mask.nnz:
            return super().__call__(query, rows, targets, threads=threads)
        if max(mask.nnz, *mask.shape, len(rows)) >= 2**31:
            raise ValueError("Use smaller query shards")
        ban = np.ascontiguousarray(mask.indptr, dtype="i4")
        donor = np.ascontiguousarray(mask.indices, dtype="i4")
        sort = np.argsort(rows, kind="stable")
        src = np.ascontiguousarray(rows[sort], dtype="i4")
        dest = np.ascontiguousarray(targets[sort], dtype="i4")
        result = np.empty((len(src), 6, len(CATEGORIES), 3), "f")
        call = self.library.blocked_doses
        call.argtypes = [ct.c_int] * 4 + [ct.c_void_p] * 11
        call.restype = ct.c_int
        code = call(
            len(src),
            len(CATEGORIES),
            threads,
            len(self.reference),
            *(
                x.ctypes.data
                for x in (
                    self.reference,
                    self.length,
                    self.offset,
                    self.donors,
                    self.tags,
                    x,
                    src,
                    dest,
                    ban,
                    donor,
                    result,
                )
            ),
        )
        if code != 0 or not np.isfinite(result).all():
            raise ArithmeticError("Profile kernel failed")
        return result[np.argsort(sort)]
