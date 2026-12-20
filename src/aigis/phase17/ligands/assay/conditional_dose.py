"""Separate co-observation, response resolution and pharmacological direction.

The orientation is derived from candidate-level probabilities. A joint
observation probability is symmetric, so it can weight a preference but
cannot determine which target wins.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def conditionals(records, query, target, grade):
    """Map one molecule to one query row, including uncertain records.

    Repeat concentrations in the same study, endpoint, assay type and target
    give one event. A decisive sign requires agreement across all repeats.
    The inputs are training observations only.
    """
    if (
        not len(query)
        or not target.size
        or query.ndim != 1
        or target.ndim != 2
        or len(query) != len(target)
        or len(grade) != len(records)
    ):
        raise ValueError("Expected aligned query, candidate and observed records")
    if not np.isin(grade, [-1, 0, 1]).all():
        raise ValueError("Use +1, -1 and zero for active, weak and uncertain")
    if len(np.unique(query[query >= 0])) != np.sum(query >= 0):
        raise ValueError("Duplicate registered molecule")
    if np.any(np.diff(np.sort(target, axis=1), axis=1) == 0):
        raise ValueError("Duplicated target")
    order = np.argsort(query)
    row = order[
        np.searchsorted(query[order], records["parent"]).clip(max=len(order) - 1)
    ]
    q = np.flatnonzero((query[row] >= 0) & (query[row] == records["parent"]))
    keep, position = np.nonzero(target[row[q]] == records["target"][q, None])
    ix = q[keep]
    grouped = np.column_stack(
        (
            row[ix],
            position,
            records["doc"][ix],
            records["kind"][ix],
            records["endpoint"][ix],
        )
    )
    keys, cluster = np.unique(grouped, axis=0, return_inverse=True)
    minimum = np.ones(len(keys), "i1")
    maximum = np.full(len(keys), -1, "i1")
    np.minimum.at(minimum, cluster.ravel(), grade[ix])
    np.maximum.at(maximum, cluster.ravel(), grade[ix])
    sign = np.where(minimum == maximum, minimum, 0)
    return keys[:, 0], keys[:, 1], sign


def estimate(x, y, owner, *, ridge=0.015):
    """Ridge logistic regression, reducing repeated observations per ligand."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if (
        x.ndim != 2
        or y.shape != (len(x),)
        or len(owner) != len(x)
        or not np.isfinite(x).all()
    ):
        raise ValueError("Invalid design")
    if not np.isin(y, [0, 1]).all() or np.unique(y).size != 2 or not ridge > 0.0:
        raise ValueError("Two observed classes and positive shrinkage required")
    _, key, count = np.unique(owner, return_inverse=True, return_counts=True)
    w = count[key.ravel()] ** (-0.5)
    w /= w.sum()
    mu = w @ x
    scale = np.sqrt(w @ ((x - mu) ** 2)).clip(0.05)
    design = np.column_stack((np.ones(len(x)), np.clip((x - mu) / scale, -6.0, 6.0)))

    def target(beta):
        logits = design @ beta
        value = w @ (np.logaddexp(0.0, logits) - y * logits) + 0.5 * ridge * (
            beta[1:] @ beta[1:]
        )
        grad = design.T @ (w * (expit(logits) - y))
        grad[1:] += ridge * beta[1:]
        return float(value), grad

    fit = minimize(
        target,
        np.zeros(design.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 160, "gtol": 1.0e-8, "ftol": 1.0e-11},
    )
    if not fit.success:
        raise ArithmeticError(str(fit.message))
    return np.vstack((mu, scale, fit.x[1:], np.full_like(mu, fit.x[0])))


def probability(x, model):
    if x.shape[-1] != model.shape[1] or model.shape[0] != 4 or np.any(model[1] <= 0.0):
        raise ValueError("Estimator not aligned with input")
    z = (x - model[0]) / model[1]
    return expit(np.clip(z, -6.0, 6.0) @ model[2] + model[3, 0])


def direction(activity, resolved, measured, *, floor=0.25):
    """Return expected net wins, given a working conditional-independent law.

    activity estimates the chance of active conditional on a decisive measured
    record. resolved estimates a decisive endpoint conditional on measurement.
    measured is the symmetric pair observation probability in upper triangle
    order. No target IDs, labels or record indicators are needed at inference.
    """
    n, k = activity.shape
    i, j = np.triu_indices(k, 1)
    if (
        resolved.shape != activity.shape
        or measured.shape != (n, len(i))
        or k < 2
        or not floor > 0.0
    ):
        raise ValueError("Check direction inputs")
    for values in (activity, resolved, measured):
        if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
            raise ValueError("Use bounded probabilities")
    active = activity * resolved
    weak = (1.0 - activity) * resolved
    positive = measured * active[:, i] * weak[:, j]
    negative = measured * weak[:, i] * active[:, j]
    excess = positive - negative
    likelihood = positive + negative
    margin = np.zeros((n, k, k))
    margin[:, i, j] = excess
    margin[:, j, i] = -excess
    count = likelihood.sum(1)
    score = k * margin.sum(2) / (floor + count[:, None])
    return score, count, margin
