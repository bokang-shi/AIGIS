"""Fit a residual ranking against a strong, frozen molecular parent.

The training labels define the conditional set size, but query inference never
receives this size. An optional inverse-curvature weight removes the increased
local leverage of molecules with many reported targets on the same slate.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from .challenger import conditional_derivatives, conditional_marginals
from .exchange_fit import data, feature_names, predict


def centre_prior(prior, *, span=6.0):
    """Stable natural scale of the incumbent's top candidate scores."""
    if not np.isfinite(prior).all() or prior.ndim != 2 or not span > 0.0:
        raise ValueError("Expected finite scores and a positive span")
    return np.maximum(np.asarray(prior, "d") - prior.max(1, keepdims=True), -span)


def row_mass(count, width, *, balance):
    """Correct for the null Hessian trace after conditioning on count.

    At equal logits each diagonal is p(1-p), with p = count / width.
    The mean of the traces is held fixed across balancing conditions.
    """
    d = np.asarray(count, dtype=float)
    if (
        d.ndim != 1
        or np.any(d <= 0.0)
        or np.any(d >= width)
        or not np.isfinite(d).all()
    ):
        raise ValueError("At least one positive and negative per row required")
    h = d * (width - d) / width
    return h.mean() / h if balance else np.ones_like(d)


def calibration(prior, labels, *, balance=True):
    y = np.asarray(labels)
    if y.shape != prior.shape or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected binary memberships")
    k = y.shape[1]
    count = y.sum(1).astype("i4")
    use = np.flatnonzero((count > 0) & (count < k))
    if not len(use):
        raise ValueError("No informative rows")
    mass = row_mass(count[use], k, balance=balance)
    s = centre_prior(prior[use])
    target = y[use]
    valid = np.ones_like(s, bool)

    def cost(scale):
        p = conditional_marginals(s * scale, valid, count[use])
        return np.sum(mass[:, None] * (p - target) * s)

    low, high = 0.25, 3.0
    if cost(low) >= 0.0:
        value = low
    elif cost(high) <= 0.0:
        value = high
    else:
        value = float(brentq(cost, low, high, xtol=1.0e-6))
    return use, mass, value


def fit_offset(fields, rows, labels, prior, *, balance=True, rounds=48, seed=316):
    """Only the supplied training rows enter scale estimation and fitting."""
    import lightgbm as lgb

    names = feature_names(fields, "conditioned")
    use, mass, scale = calibration(prior[rows], labels[rows], balance=balance)
    aligned = rows[use]
    offset = centre_prior(prior[aligned]) * scale
    reference = labels[aligned]
    valid = np.ones_like(offset, bool)

    def likelihood(raw, dataset):
        g, h = conditional_derivatives(
            offset + raw.reshape(offset.shape), reference, valid
        )
        return (g * mass[:, None]).ravel(), (h * mass[:, None]).ravel()

    params = {
        "objective": likelihood,
        "num_leaves": 9,
        "num_threads": 1,
        "lambda_l2": 4.0,
        "max_bin": 63,
        "min_data_in_leaf": 96,
        "learning_rate": 0.055,
        "seed": seed,
        "deterministic": True,
        "force_col_wise": True,
        "verbosity": -1,
        "metric": "None",
    }
    archive = lgb.Dataset(
        data(fields, aligned, names), label=reference.ravel(), feature_name=names
    )
    return lgb.train(params, archive, num_boost_round=rounds), scale


def offset(model, scale, fields, rows, *, radius=0.45):
    """Apply only the bounded correction, leaving the parent scores intact."""
    if not np.isfinite(scale) or scale <= 0 or not radius > 0.0:
        raise ValueError("Invalid scale")
    raw = predict(model, fields, rows, "conditioned").astype("d") / scale
    raw -= np.median(raw, axis=1, keepdims=True)
    return radius * np.tanh(raw / radius)
