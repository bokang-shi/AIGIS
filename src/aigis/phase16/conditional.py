"""Optional conditional transfer on observed pharmacological response.

The reference rows start with measurements on the recipient, followed by
measurements on its donors. A new query contributes no measurements.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np


class Transfer(NamedTuple):
    masked: np.ndarray
    residual: np.ndarray
    variance_removed: np.ndarray

    def combine(self, own_prediction=None, weight=1.0):
        """Use all recipient data when an additional full fit is available."""
        base = self.masked if own_prediction is None else np.asarray(own_prediction)
        if base.shape != self.masked.shape:
            raise ValueError("one prediction is required for every query")
        return base + weight * self.residual


def _solve(k, y):
    """Positive-definite solve without explicitly inverting the kernel."""
    x = np.linalg.cholesky(k)
    return np.linalg.solve(x.T, np.linalg.solve(x, y))


def conditional_transfer(reference, query, response, n_own, *, ridge=0.2):
    """Condition on the recipient before borrowing variation from donors.

    Reference has shape (n,n), query has shape (m,n) and response contains
    n observed log potencies relative to a common reference. The first
    n_own observations are the recipient's. Do not zero-fill unassayed
    interactions. Variance reduction depends on support geometry alone.
    """
    k = np.asarray(reference, dtype=np.float64)
    h = np.asarray(query, dtype=np.float64)
    y = np.asarray(response, dtype=np.float64)
    n = y.size
    if k.shape != (n, n) or h.ndim != 2 or h.shape[1] != n or y.ndim != 1:
        raise ValueError("incompatible reference, query or response shape")
    if not isinstance(n_own, (int, np.integer)) or not 0 <= n_own <= n:
        raise ValueError("invalid number of recipient observations")
    if not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("ridge must be finite and positive")
    if not np.isfinite(y).all() or not np.isfinite(k).all() or not np.isfinite(h).all():
        raise ValueError("inputs must be finite")
    if not np.allclose(k, k.T, atol=1.0e-6):
        raise ValueError("reference covariance is not symmetric")

    a = n_own
    v = k + ridge * np.eye(n)
    if a:
        right = np.column_stack((y[:a], v[:a, a:]))
        solution = _solve(v[:a, :a], right)
        matched = h[:, :a] @ solution[:, 0]
        innovation = y[a:] - v[a:, :a] @ solution[:, 0]
        conditional = v[a:, a:] - v[a:, :a] @ solution[:, 1:]
        cross = h[:, a:] - h[:, :a] @ solution[:, 1:]
    else:
        matched = np.zeros(len(h))
        innovation, conditional, cross = y, v, h
    if a == n:
        return Transfer(matched, np.zeros(len(h)), np.zeros(len(h)))
    weight = _solve(conditional, cross.T)
    shift = weight.T @ innovation
    variance = np.einsum("ij,ji->i", cross, weight)
    return Transfer(matched, shift, np.maximum(variance, 0.0))


def covariance(morgan, mean_five, receptor, endpoint, *, offset=0.5, power=2):
    """Product of matching ligand, receptor and endpoint covariance blocks.

    Mean_five is mean Tanimoto over five fingerprints, including Morgan.
    Each argument may be a reference matrix or a query-to-reference block.
    """
    if not isinstance(power, (int, np.integer)) or power < 1 or offset < 0:
        raise ValueError("kernel needs a positive integer power and nonnegative offset")
    a, b, r, e = (
        np.asarray(z, dtype=float) for z in (morgan, mean_five, receptor, endpoint)
    )
    if not (a.shape == b.shape == r.shape == e.shape):
        raise ValueError("all blocks must have matching shapes")
    return ((0.54 * a + 0.46 * b) ** power + offset) * r * e
