"""Candidate-specific chemical interpolation conditional on recorded evidence.

For each candidate t, let S contain the analogues with a measured classification
at t. Write M = (K[S,S] + lambda I)^-1, v = K[S,q], a = active indicator on S,
and f = smoothed active fraction among measured training examples at t.

The two projections v'Ma and v'M(1-a) allow negative coefficients for chemically
redundant analogues. Their sum v'M1 is evidence of local exposure. The conditional
contrast v'M(a-f)/sqrt(1+lambda-v'Mv) removes the receptor-specific base rate.
v'Mv estimates chemical coverage, log(1+1'M1) estimates redundancy-adjusted
precision, and (1'Ma+f)/(1+1'M1)-f estimates local prevalence drift. The two
kernels are the elementwise square and eighth power of the mean molecular Dice.
These are model features, never thresholded as activity probabilities.
"""

from __future__ import annotations

import ctypes as ct

import numpy as np


class Interpolate:
    def __init__(self, library):
        self.fn = ct.CDLL(str(library)).response17
        self.fn.argtypes = [ct.c_void_p] * 3 + [ct.c_int] * 3 + [ct.c_void_p]
        self.fn.restype = ct.c_int

    def __call__(self, gram, positive, weak, prior):
        a = np.asarray(positive)
        w = np.asarray(weak)
        if a.ndim != 3 or w.shape != a.shape:
            raise ValueError("Expected matched binary Q x D x T panels")
        if not np.all(((a == 1) | (a == 0)) & ((w == 1) | (w == 0))) or np.any(
            (a != 0) & (w != 0)
        ):
            raise ValueError("Each observed pair must be active or weak exclusively")
        q, d, t = a.shape
        g = np.ascontiguousarray(gram, dtype="f")
        targets = np.ascontiguousarray((a.astype("u1") + 2 * w.astype("u1")).transpose(0, 2, 1))
        f = np.ascontiguousarray(prior, dtype="f")
        if (
            g.shape != (q, d + 1, d + 1)
            or f.shape != (q, t)
            or not np.isfinite(g).all()
            or not np.all((f >= 0.0) & (f <= 1.0))
        ):
            raise ValueError(
                "Expected query-first square Gram matrices and valid per-target priors"
            )
        out = np.empty((q, t, 12), "f")
        rc = self.fn(
            g.ctypes.data, targets.ctypes.data, f.ctypes.data, q, d, t, out.ctypes.data
        )
        if rc or not np.isfinite(out).all():
            raise ValueError("Invalid conditional solve")
        return out


def prevalence(active_counts, weak_counts, strength=4.0):
    a, w = (np.asarray(x, dtype="d") for x in (active_counts, weak_counts))
    if a.ndim != 1 or w.shape != a.shape or np.any((a < 0) | (w < 0)) or strength <= 0.0:
        raise ValueError("Expected aligned counts and positive smoothing")
    center = (a.sum() + 0.5) / (a.sum() + w.sum() + 1.0)
    return ((a + strength * center) / (a + w + strength)).astype("f")


from functools import lru_cache


@lru_cache(None)
def _scale(dtype, device):
    import torch

    return torch.tensor([6.0, 6.0, 8.0, 6.0, 1.0, 5.0] * 2, device=device, dtype=dtype)


def transform(x):
    import torch

    return torch.asinh(x * _scale(x.dtype, x.device))
