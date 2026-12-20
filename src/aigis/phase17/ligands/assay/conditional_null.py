"""Analytic response matching nulls, conditional on measurement and chemistry.

Random assignment of the response tags to the eligible measured ligands of
one target preserves their number, co-occurrence and similarity spectrum.
For each tag the marginal distribution is a simple sample without replacement.
The implementation reports means and marginal variances, not joint p-values.
"""

from __future__ import annotations

import ctypes as ct

import numpy as np
from scipy.sparse import csr_matrix

from .whole_dose import CATEGORIES, packed


class ConditionalNull:
    """Reuse the packed reference owned by an AllDoses or BlockedDoses bank."""

    def __init__(self, path, bank):
        self.bank = bank
        self.library = ct.CDLL(str(path))
        self.call = self.library.response_null
        self.call.argtypes = [ct.c_int] * 4 + [ct.c_void_p] * 11
        self.call.restype = ct.c_int
        if not 0 < len(bank.reference) < 2**31 or not 1 <= len(CATEGORIES) <= 15:
            raise ValueError("Check the reference and number of response tags")
        if bank.tags.max(initial=0) >= 1 << len(CATEGORIES):
            raise ValueError("Reference tags do not match the response definition")

    def __call__(self, query, rows, targets, *, exclude=None, threads=1):
        """Return E and Var of each raw statistic plus eligible tag counts.

        Statistics are maximum similarity, sum of eighth powers and sum of
        24th powers. The first five views are individual Dice similarities
        and the sixth averages Dice before exponentiation. All eligibility
        filters precede the conditional calculation.
        """
        x = packed(query)
        n = len(rows)
        if not 0 < n < 2**31 or not 1 <= threads <= 256 or len(x) >= 2**31:
            raise ValueError("Check request size or worker count")
        ref = self.bank
        for a, limit in ((rows, len(x)), (targets, ref.n_targets)):
            if (
                a.shape != (n,)
                or a.dtype.kind not in "iu"
                or a.min() < 0
                or a.max() >= limit
            ):
                raise ValueError("Invalid compound or target coordinates")
        offsets = np.zeros(len(x) + 1, "i4")
        omit = np.zeros(1, "i4")
        if exclude is not None:
            ban = csr_matrix(exclude, dtype=bool, copy=True)
            if ban.shape != (len(x), len(ref.reference)) or ban.nnz >= 2**31:
                raise ValueError("Incorrect eligibility matrix")
            ban.check_format(full_check=True)
            ban.eliminate_zeros()
            if ban.nnz:
                offsets = np.ascontiguousarray(ban.indptr, "i4")
                omit = np.ascontiguousarray(ban.indices, "i4")
        sort = np.argsort(rows, kind="stable")
        src = np.ascontiguousarray(rows[sort], "i4")
        dest = np.ascontiguousarray(targets[sort], "i4")
        h = len(CATEGORIES)
        out = np.empty((n, 37 * h), "d")
        code = self.call(
            n,
            h,
            threads,
            len(ref.reference),
            *(
                v.ctypes.data
                for v in (
                    ref.reference,
                    ref.length,
                    ref.offset,
                    ref.donors,
                    ref.tags,
                    x,
                    src,
                    dest,
                    offsets,
                    omit,
                    out,
                )
            ),
        )
        if code or not np.isfinite(out).all():
            raise ArithmeticError("Invalid conditional moments")
        out = out[np.argsort(sort)]
        moments = out[:, : 36 * h].reshape(n, 2, 6, h, 3)
        return moments[:, 0], moments[:, 1], out[:, 36 * h :].astype("i4")


def centered(observed, mean, variance, *, ridge=(0.04, 0.6**8, 0.6**24)):
    """Signed residuals and their regularised marginal standardisation.

    The residuals use raw statistics. Applying nonlinear scores separately
    to observed and mean statistics yields a plug-in reference, not the
    expectation of that nonlinear score under random assignment.
    """
    if (
        observed.shape != mean.shape
        or observed.shape != variance.shape
        or observed.ndim != 4
    ):
        raise ValueError("Expected aligned query-by-view-by-tag-by-statistic arrays")
    if observed.shape[1:] != (6, len(CATEGORIES), 3):
        raise ValueError("Check views, category count and statistics")
    noise = np.asarray(ridge, dtype="d")
    if noise.shape != (3,) or not np.all(noise > 0.0) or not np.isfinite(noise).all():
        raise ValueError("Supply three positive noise floors")
    if any(
        not np.isfinite(x).all() or np.any(x < 0.0) for x in (observed, mean, variance)
    ):
        raise ValueError("Expected finite, nonnegative moments")
    residual = np.asarray(observed, dtype="d") - mean
    # The factual bank emits float32, so an invariant cell can differ at a
    # rounding bit. Such cells contain no test of the label arrangement.
    residual = np.where(variance > 1.0e-22, residual, 0.0)
    return residual, residual / np.sqrt(variance + noise * noise)
