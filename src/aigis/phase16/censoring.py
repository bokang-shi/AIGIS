"""Gaussian response fitting with exact and one-sided potency measurements."""

from __future__ import annotations

import numpy as np


def truncated_mean(center, limit, direction, sd):
    """Conditional latent measurement for a known lower (+1) or upper (-1) limit.

    Here a larger score denotes stronger activity. For example, an IC50
    reported as greater than a concentration implies an upper bound on pX.
    """
    from scipy.special import log_ndtr

    mu, bound, sign, sigma = np.broadcast_arrays(
        *(np.asarray(v, dtype=np.float64) for v in (center, limit, direction, sd))
    )
    if not all(np.isfinite(v).all() for v in (mu, bound, sign, sigma)):
        raise ValueError("inputs must be finite")
    if not np.all(np.abs(sign) == 1) or not np.all(sigma > 0):
        raise ValueError("direction must be +1 or -1, and sd must be positive")
    z = sign * (mu - bound) / sigma
    ratio = np.exp(-0.5 * z * z - 0.5 * np.log(2 * np.pi) - log_ndtr(z))
    return mu + sign * sigma * ratio


def fit_bounds(kernel, measurements, directions, *, ridge=0.2, iterations=8):
    """Fit a kernel response by iterating truncated expectations and ridge solves.

    Pass the reference covariance before adding observation noise. Directions
    are zero for exact values, +1 for lower limits and -1 for upper limits.
    Do not pass unmeasured interactions. Returned coefficients multiply the
    query-to-reference covariance. Zero iterations treats limits as points.
    """
    from scipy.linalg import cho_factor, cho_solve

    k = np.asarray(kernel, dtype=np.float64)
    y = np.asarray(measurements, dtype=np.float64)
    d = np.asarray(directions)
    if y.ndim != 1 or k.shape != (y.size, y.size) or y.shape != d.shape or not len(y):
        raise ValueError("incompatible kernel, observations or directions")
    if not np.isfinite(y).all() or not np.isin(d, [-1, 0, 1]).all():
        raise ValueError("measurements must be finite and directions one of -1, 0, 1")
    if not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("ridge must be finite and positive")
    if not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError("iterations must be a nonnegative integer")
    limited = d != 0
    factor = cho_factor(k + ridge * np.eye(len(y)), lower=True)
    latent = y.copy()
    weights = cho_solve(factor, latent)
    if limited.any():
        for _ in range(iterations):
            prediction = latent[limited] - ridge * weights[limited]
            latent[limited] = truncated_mean(
                prediction, y[limited], d[limited], np.sqrt(ridge)
            )
            weights = cho_solve(factor, latent)
    return weights
