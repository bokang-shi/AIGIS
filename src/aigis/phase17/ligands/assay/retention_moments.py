"""Uncertainty of a shortlist replacement under independent sign profiles.

Exact first and second moments of the change in a molecule's share of
retained positive signs. Predictions are taken as given. These moments refer
to unobserved records, not parameter uncertainty of the fitted model.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=12)
def _integrators(width):
    """Polynomial quadrature on [0,1] with ordinary and -log(x) weights.

    If L_j(x) is the shifted Legendre polynomial, integrating L_j(x) times
    -log(x) gives 1 for j=0 and (-1)^j/(j*(j+1)) for j>=1. Project the log
    onto polynomials through degree width-1. A width-node Gaussian rule
    integrates the projected weight times any polynomial of that degree.
    """
    if width < 1:
        raise ValueError("Positive polynomial width required")
    t, w = np.polynomial.legendre.leggauss(width)
    j = np.arange(1, width, dtype=float)
    coefficients = np.r_[1.0, (-1.0) ** j * (2.0 * j + 1.0) / (j * (j + 1.0))]
    adjusted = np.polynomial.legendre.legval(t, coefficients)
    return (1.0 + t) * 0.5, w * 0.5, w * adjusted * 0.5


def exchange_moments(p, selected):
    """Return E[Z], E[Z²] and SD(Z) for all candidate replacements.

    Z=(Y_new-Y_old)/N, with Y binary and N the number of all positives in
    the candidate set. Z=0 when N=0. The three outputs have shape
    (batch, selected positions, candidates). They include zero for keeping the
    same target. Use modest batch sizes since this is a pairwise operation.
    """
    a = np.asarray(p, dtype=float)
    s = np.asarray(selected)
    if a.ndim != 2 or s.ndim != 2 or not a.size or not s.size or len(s) != len(a):
        raise ValueError("Expected probabilities and selected positions")
    if not np.isfinite(a).all() or np.any((a < 0) | (a > 1)):
        raise ValueError("Use probabilities in [0,1]")
    if (
        s.dtype.kind not in "iu"
        or np.any((s < 0) | (s >= a.shape[1]))
        or np.any(np.diff(np.sort(s, 1), 1) == 0)
    ):
        raise ValueError("Selected positions must be distinct and in range")
    n, k = s.shape
    rows = np.arange(n)[:, None]
    positions = np.arange(k)
    x, w, w2 = _integrators(a.shape[1])
    base = 1.0 + (x[None, :, None] - 1.0) * a[:, None, :]
    mass = base.prod(axis=2)
    scaled = a[:, None, :] / base
    first = ((mass * w)[:, None, :] @ scaled)[:, 0]
    second = ((mass * w2)[:, None, :] @ scaled)[:, 0]
    subset = a[rows, s][:, None, :]
    left = subset / (1.0 + (x[None, :, None] - 1.0) * subset)
    product = (left * (mass * x * w2)[:, :, None]).transpose(0, 2, 1) @ scaled
    product[rows, positions, s] = second[rows, s]
    mean = first[:, None, :] - first[rows, s, None]
    square = second[:, None, :] + second[rows, s, None] - 2.0 * product
    variance = square - mean**2
    if variance.min() < -1.0e-10:
        raise ArithmeticError("Inconsistent second moment")
    return mean, square.clip(0.0), np.sqrt(variance.clip(0.0))


def uncertainty_bound(active_sd, weak_sd, cost):
    """Bound the SD of an active gain minus a weak loss by the triangle inequality.

    Cross-sign correlation may be unknown. Cost can be a single scalar or
    one value per molecule.
    """
    a = np.asarray(active_sd, dtype=float)
    w = np.asarray(weak_sd, dtype=float)
    c = np.asarray(cost, dtype=float).reshape(-1, 1, 1)
    if a.ndim != 3 or a.shape != w.shape or len(c) not in (1, len(a)):
        raise ValueError("Check the dimensions of the moments and costs")
    if any(not np.isfinite(z).all() or np.any(z < 0) for z in (a, w, c)):
        raise ValueError("Use nonnegative standard deviations and costs")
    return a + c * w
