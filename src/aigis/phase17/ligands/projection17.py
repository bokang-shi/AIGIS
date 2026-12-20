"""Information attribution to a set of structurally redundant witnesses.

A = K + lambda I, k = ligand-query kernel. For candidate j with evidence
on witness subset S and complement T, the global coverage k' A^-1 k is
reduced by a[S]' (A^-1)[S,S]^-1 a[S] on dropping S, for a = A^-1 k.
This is a block-elimination identity, not a response or assay probability.
The full conditional complement is handled analytically, without outcomes
for any unknown target on a query or an unmeasured reference pair.
"""

from __future__ import annotations

import ctypes as ct

import numpy as np
from scipy.linalg.lapack import spotrf, spotri

from .support17 import POWERS, RIDGE


class Projection:
    def __init__(self, library):
        self.fn = ct.CDLL(str(library)).projection17
        self.fn.argtypes = [ct.c_void_p] * 5 + [ct.c_int, ct.c_int, ct.c_void_p]
        self.fn.restype = ct.c_int

    def one(self, gram, membership, power, tau):
        g = np.asarray(gram, dtype="f")
        if g.ndim != 2 or g.shape[0] != g.shape[1] or tau <= 0.0:
            raise ValueError("Non-square Gram matrix or non-positive regularisation")
        k = np.ascontiguousarray(g[0, 1:] ** power)
        A = np.ascontiguousarray(g[1:, 1:] ** power)
        A.flat[:: len(k) + 1] += tau
        L, info = spotrf(A, lower=1, clean=0, overwrite_a=0)
        if info != 0:
            raise ValueError("Non-positive Gram matrix")
        B, info = spotri(L, lower=1, overwrite_c=1)
        if info != 0:
            raise ArithmeticError("Singular precision matrix")
        B = np.tril(B)
        B += np.tril(B, -1).T
        a = B @ k
        support = np.asarray(membership.T, order="C", dtype="u1")
        if support.ndim != 2 or support.shape[1] != len(k):
            raise ValueError("Unexpected donor annotations")
        result = np.zeros((len(support), 5), "f")
        if self.fn(
            A.ctypes.data,
            B.ctypes.data,
            k.ctypes.data,
            a.ctypes.data,
            support.ctypes.data,
            len(k),
            len(support),
            result.ctypes.data,
        ):
            raise ValueError("Invalid support matrix or nonpositive principal block")
        residual = max(float(g[0, 0] ** power - k @ a), 1.0e-6)
        return np.column_stack(
            [
                result,
                np.log1p(result[:, 1] / residual),
                result[:, 1] / np.maximum(result[:, 0], 1.0e-6),
                result[:, 1] - result[:, 4],
            ]
        )

    def __call__(self, grams, obs, keep):
        if (
            obs.ndim != 3
            or obs.shape[:2] != keep.shape
            or grams.shape != (obs.shape[0], obs.shape[1] + 1, obs.shape[1] + 1)
        ):
            raise ValueError(
                "Expected [query, ligand, target] observations, query-first Gram matrices"
            )
        out = np.empty((obs.shape[0], obs.shape[2], 8 * len(POWERS)), "f")
        for i, g in enumerate(grams):
            ix = np.r_[0, np.flatnonzero(keep[i]) + 1]
            if len(ix) < 2:
                raise ValueError("Empty reference neighbourhood")
            gram = g[np.ix_(ix, ix)]
            hits = obs[i, keep[i]]
            out[i] = np.column_stack(
                [self.one(gram, hits, p, tau) for p, tau in zip(POWERS, RIDGE)]
            )
        if not np.isfinite(out).all():
            raise ArithmeticError("Non-finite output")
        return out
