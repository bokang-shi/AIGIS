"""Unlabelled changes in the fraction of broad reported target profiles.

This is a transductive option. The primary per-molecule method requires no
cohort. Source probabilities may be calibrated on source held predictions.
The destination has no observed target records in this calculation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit


def _logit(x):
    return logit(np.clip(np.asarray(x, dtype="d"), 1.0e-7, 1.0 - 1.0e-7))


@dataclass(frozen=True)
class Calibration:
    source: float
    intercept: float
    slope: float

    def transform(self, scores):
        return expit(self.intercept + self.slope * _logit(scores))


def fitted_calibration(source_scores, source_labels):
    """Platt calibration on one OOF broad-profile score per source molecule.

    The regularisation adds one unit of curvature around the identity.
    A non-negative slope preserves the meaning of the two components.
    """
    y = np.asarray(source_labels, dtype="d")
    x = _logit(source_scores)
    if (
        x.shape != y.shape
        or x.ndim != 1
        or not np.all((y == 1) | (y == 0))
        or not 0.0 < y.mean() < 1.0
    ):
        raise ValueError("Expected aligned broad-profile indicators in the source data")
    prior = np.array([0.0, 1.0])

    def cost(t):
        z = t[0] + x * t[1]
        difference = t - prior
        residual = expit(z) - y
        return (
            np.logaddexp(0.0, z) - z * y
        ).sum() + 0.5 * difference @ difference, np.array(
            [residual.sum(), residual @ x]
        ) + difference

    result = minimize(
        cost,
        prior,
        method="L-BFGS-B",
        jac=True,
        bounds=[(None, None), (0.0, None)],
        options={"ftol": 1.0e-12, "maxiter": 100},
    )
    if not result.success:
        raise ArithmeticError(result.message)
    return Calibration(float(y.mean()), float(result.x[0]), float(result.x[1]))


def prevalence(scores, source, groups, *, center=None, concentration=1.0):
    """Estimate the target-group event probability under binary label shift.

    Assuming invariant distributions of structure given broad vs narrow,
    the density ratio at destination proportion t is
        q*t / p + (1-q)*(1-t)/(1-p)
    for calibrated source posterior q and training event proportion p.
    Maximise the sum of its logarithm within each group, with a single
    pseudo-observation split at the source rate by default. The derivative
    is strictly decreasing, making vectorised bisection exact to tolerance.
    """
    prior = float(source if center is None else center)
    source = float(source)
    score = np.asarray(scores, dtype="d")
    if not (0.0 < prior < 1.0 and 0.0 < source < 1.0 and concentration > 0.0):
        raise ValueError("Invalid priors")
    if (
        score.ndim != 1
        or not np.all((score >= 0.0) & (score <= 1.0))
        or score.size == 0
    ):
        raise ValueError("Expected a nonempty vector of probabilities")
    if np.shape(groups) != score.shape:
        raise ValueError("One group per query is required")
    _, index = np.unique(groups, return_inverse=True)
    count = int(index.max()) + 1
    p = source * (1.0 - score)
    gap = score - source
    a = np.zeros(count)
    b = np.ones(count)
    for _ in range(49):
        mid = 0.5 * (a + b)
        term = gap / (p + mid[index] * gap)
        gradient = np.bincount(index, weights=term, minlength=count) + concentration * (
            prior - mid
        ) / (mid * (1.0 - mid))
        a = np.where(gradient > 0.0, mid, a)
        b = np.where(gradient > 0.0, b, mid)
    return (0.5 * (a + b))[index]


def odds(weights, calibration, groups=None):
    """Total event multiplier including source calibration and target shift."""
    scores = calibration.transform(weights)
    if groups is None:
        change = 0.0
    else:
        target = prevalence(scores, calibration.source, groups)
        change = _logit(target) - _logit(calibration.source)
    return np.exp(np.clip(_logit(scores) - _logit(weights) + change, -18.0, 18.0))
