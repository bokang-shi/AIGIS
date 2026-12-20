"""Training-only chemical likelihood ratio for mixing supported and novel receptors."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def neighbour_features(similarity, k=4):
    """Similarity rows are sorted descending, in a representation fixed before evaluation."""
    sim = np.asarray(similarity, dtype=float)
    if sim.ndim != 2 or sim.shape[1] < k or k <= 0 or not np.isfinite(sim).all():
        raise ValueError("Expected finite nearest-neighbour similarities")
    if np.any(np.diff(sim, axis=1) > 1e-6):
        raise ValueError("Sort decreasing by similarity")
    return np.column_stack([sim[:, :k].mean(1), sim[:, 0] - sim[:, :k].mean(1)])


@dataclass(frozen=True)
class Familiarity:
    """Class-balanced logistic likelihood ratio fitted on nested training episodes."""

    coefficients: np.ndarray
    intercept: float

    @staticmethod
    def fit(features, supported, unseen, ridge=0.02, iterations=30):
        x = np.asarray(features, dtype=float)
        a = np.asarray(supported, dtype=float)
        b = np.asarray(unseen, dtype=float)
        if (
            x.ndim != 2
            or a.shape != (len(x),)
            or b.shape != a.shape
            or not np.isfinite(x).all()
            or np.any(a < 0.0)
            or np.any(b < 0.0)
            or a.sum() <= 0
            or b.sum() <= 0
            or ridge <= 0.0
        ):
            raise ValueError("Training episodes require both kinds of evidence")
        a = 0.5 * a / a.sum()
        b = 0.5 * b / b.sum()
        w = a + b
        mean = w @ x
        sd = np.sqrt(w @ ((x - mean) ** 2)).clip(1.0e-6)
        z = np.column_stack([np.ones(len(x)), (x - mean) / sd])
        reg = ridge * np.eye(z.shape[1])
        reg[0, 0] = 0.0
        beta = np.zeros(z.shape[1])
        for _ in range(iterations):
            p = 1.0 / (1.0 + np.exp(-(z @ beta).clip(-25.0, 25.0)))
            H = z.T @ (z * (w * p * (1 - p))[:, None]) + reg
            d = np.linalg.solve(H, z.T @ (w * p - a) + reg @ beta)
            beta -= d
            if np.abs(d).max() < 1.0e-9:
                break
        slope = beta[1:] / sd
        return Familiarity(slope, float(beta[0] - mean @ slope))

    def log_ratio(self, features):
        return np.asarray(features) @ self.coefficients + self.intercept


def shift_supported(
    scores, presence, log_ratio, *, levels=(0.95, 0.999), strength=1.0, limit=2.0
):
    """Adjust support odds in standardized tail units.

    One tail unit spans the two reference quantiles. A local exponential-tail
    approximation converts the fitted log odds into that score scale.
    """
    lo, hi = levels
    x = np.asarray(scores)
    p = np.asarray(presence)
    delta = np.asarray(log_ratio)
    if not 0 < lo < hi < 1 or limit <= 0 or x.ndim != 2 or delta.shape != (len(x),):
        raise ValueError("Mismatched quantiles, scores or query odds")
    if p.shape not in ((x.shape[1],), x.shape):
        raise ValueError("Expected receptor support flags")
    correction = strength * delta.clip(-limit, limit) / np.log((1.0 - lo) / (1.0 - hi))
    return x + p * correction[:, None]
