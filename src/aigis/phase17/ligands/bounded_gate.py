"""Candidate-dependent use of a complementary molecular score.

A large latent discrepancy does not imply a proportionally large correction.
The gate learns how far to depart from a trusted parent model with a fixed
range and an explicit pairwise objective. Predictor order, auxiliary views
and source prevalence can be features, but evaluation labels cannot.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def contrasts(observed, positions, *, budget=10):
    """Contrast opposite outcomes within the existing shortlist.

    Pairs receive symmetric importance at early positions and near the
    admission boundary. The order does not depend on query labels.
    """
    y = np.asarray(observed)
    if y.ndim != 2 or not np.isin(y, (0, 1)).all() or positions.shape != y.shape:
        raise ValueError("Use aligned binary outcomes and rank positions")
    n, k = y.shape
    if not np.all(np.sort(positions, axis=1) == np.arange(k)) or not 0 < budget <= k:
        raise ValueError("Use ordinal positions for a valid shortlist")
    rank = 1.0 + positions
    importance = 0.75 / rank + 0.25 * np.exp(-np.abs(rank - budget - 0.5) / 2.5)
    q, a, b = np.nonzero((y[:, :, None] == 1) & (y[:, None, :] == 0))
    if not len(q):
        raise ValueError("No observed–unreported comparison")
    weights = np.sqrt(importance[q, a] * importance[q, b])
    norm = np.bincount(q, weights, minlength=n)
    return q * k + a, q * k + b, weights / norm[q]


def projection(x, z, i, j, w, score):
    """Remove the old-score component on informative comparison directions."""
    fields = x.reshape(-1, x.shape[-1])
    prior = score.ravel()
    target = z.ravel()
    prob = expit(prior[i] - prior[j])
    importance = w * prob * (1.0 - prob)
    gram = np.zeros((x.shape[-1], x.shape[-1]))
    rhs = np.zeros(x.shape[-1])
    for a in range(0, len(i), 32768):
        sl = slice(a, a + 32768)
        old = (fields[i[sl]] - fields[j[sl]]).astype("d")
        dz = target[i[sl]] - target[j[sl]]
        weighted = importance[sl, None] * old
        gram += old.T @ weighted
        rhs += weighted.T @ dz
    gram[np.diag_indices(len(rhs))] += 0.02 * np.maximum(gram.diagonal(), 1.0e-5)
    return np.linalg.solve(gram, rhs)


def objective(beta, x, z, score, i, j, w, cap, ridge, prior):
    a = expit(prior + x @ beta)
    effective = score + cap * a * z
    margin = effective[j] - effective[i]
    # log(1+exp(margin)), and its exact gradient through alpha.
    loss = w @ np.logaddexp(0.0, margin)
    adjoint = w * expit(margin)
    response = np.bincount(j, adjoint, minlength=len(z)) - np.bincount(
        i, adjoint, minlength=len(z)
    )
    derivative = x.T @ (response * cap * z * a * (1.0 - a))
    return loss + 0.5 * ridge * (beta @ beta), derivative + ridge * beta


@dataclass(frozen=True)
class Gate:
    beta: np.ndarray
    nuisance: np.ndarray
    cap: float
    prior: float

    def apply(self, condition, discrepancy, previous):
        if (
            condition.shape[:2] != discrepancy.shape
            or previous.shape[:2] != discrepancy.shape
        ):
            raise ValueError("Mismatch between candidate axes")
        a = self.cap * expit(self.prior + condition @ self.beta)
        correction = discrepancy - previous @ self.nuisance
        return a * np.clip(correction, -2.5, 2.5), a


def fit_gate(
    context,
    discrepancy,
    previous,
    score,
    observed,
    positions,
    *,
    project=False,
    cap=0.4,
    start=0.10,
    ridge=0.7,
):
    """Fit bounded mixing weights. The regularisation acts on log odds."""
    if not 0.0 < start < cap or ridge < 0 or context.ndim != 3 or previous.ndim != 3:
        raise ValueError("Invalid model configuration")
    if (
        context.shape[:2] != score.shape
        or observed.shape != score.shape
        or previous.shape[:2] != score.shape
    ):
        raise ValueError("Check the calibration axes")
    i, j, w = contrasts(observed, positions)
    prior = np.log(start / (cap - start))
    n = previous.shape[-1]
    nuisance = (
        projection(previous, discrepancy, i, j, w, score) if project else np.zeros(n)
    )
    residual = discrepancy - previous @ nuisance
    features = context.reshape(-1, context.shape[-1]).astype("d")
    effective = np.clip(residual, -2.5, 2.5).ravel()
    parameters = (
        features,
        effective,
        score.ravel().astype("d"),
        i,
        j,
        w,
        cap,
        ridge,
        prior,
    )
    solution = minimize(
        objective,
        np.zeros(features.shape[1]),
        args=parameters,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 50, "gtol": 1.0e-6, "ftol": 1.0e-11},
    )
    if not solution.success or not np.isfinite(solution.fun):
        raise RuntimeError(solution.message)
    return Gate(solution.x, nuisance, cap, prior)
