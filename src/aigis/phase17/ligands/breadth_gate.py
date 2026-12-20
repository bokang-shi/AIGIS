"""Corrections conditional on the breadth of a recorded target profile."""

from __future__ import annotations

import numpy as np
from scipy.special import logit


def split(probability, if_selected, broad):
    """Decompose each marginal into compact- and broad-profile conditionals.

    if_selected is P(broad given candidate selected), broad is P(broad).
    Clamp their joint mass to the Frechet bounds to absorb archive rounding.
    A class of mass zero is immaterial and receives the original marginal.
    """
    p, a, g = (np.asarray(x, dtype="d") for x in (probability, if_selected, broad))
    if p.ndim != 2 or a.shape != p.shape or g.shape != (len(p), 1):
        raise ValueError("Expected aligned marginals and a column of class masses")
    if not all(
        np.isfinite(x).all() and np.all((x >= 0.0) & (x <= 1.0)) for x in (p, a, g)
    ):
        raise ValueError("Probabilities must lie in [0,1]")
    joint = np.clip(p * a, np.maximum(0.0, p - (1.0 - g)), np.minimum(g, p))
    low = np.divide(p - joint, 1.0 - g, out=p.copy(), where=g < 1.0)
    high = np.divide(joint, g, out=p.copy(), where=g > 0.0)
    return low.clip(0.0, 1.0), high.clip(0.0, 1.0)


def revise(probability, delta, *, conserve=True):
    """Apply an odds adjustment, preserving the expected number of memberships.

    The intercept is independent of the target and chosen without any held
    annotations. It is identified by the supplied marginal predictions.
    """
    p, d = (np.asarray(x, dtype="d") for x in (probability, delta))
    if p.ndim != 2 or p.shape != d.shape or not p.size:
        raise ValueError("Check the slate dimensions")
    if (
        not np.isfinite(p).all()
        or not np.isfinite(d).all()
        or np.any((p < 0.0) | (p > 1.0))
    ):
        raise ValueError("Check the odds adjustment")
    if np.max(np.abs(d)) > 80.0:
        raise ValueError("Unstable log odds")

    def move(z):
        a = p * np.exp(d + z)
        return a / (1.0 - p + a)

    if not conserve:
        return move(0.0)
    budget = p.sum(1, keepdims=True)
    a = -d.max(1, keepdims=True)
    b = -d.min(1, keepdims=True)
    for _ in range(38):
        m = 0.5 * (a + b)
        below = move(m).sum(1, keepdims=True) < budget
        a = np.where(below, m, a)
        b = np.where(below, b, m)
    result = move(0.5 * (a + b))
    if np.max(np.abs(result.sum(1) - budget.ravel())) > 1.0e-7:
        raise ArithmeticError("Cardinality constraint failed")
    return result


def recombine(probability, if_selected, broad, low_delta, high_delta, *, conserve=True):
    """Marginalise two dose-free, structure-only expert updates."""
    low, high = split(probability, if_selected, broad)
    return (1.0 - broad) * revise(low, low_delta, conserve=conserve) + broad * revise(
        high, high_delta, conserve=conserve
    )


def change(before, after, spread, *, weight=0.5, limit=0.45):
    """Express the probabilistic change in the units of the parent ranker."""
    if before.shape != after.shape or spread.shape != (len(before), 1):
        raise ValueError("Expected a scale column")
    if not np.isfinite(spread).all() or np.any(spread <= 0) or not limit > 0.0:
        raise ValueError("Check normalisation")

    def odds(x):
        return logit(np.asarray(x, dtype=float).clip(1.0e-7, 1.0 - 1.0e-7))

    displacement = weight * (odds(after) - odds(before)) / spread
    return limit * np.tanh(displacement / limit)
