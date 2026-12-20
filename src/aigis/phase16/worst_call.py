"""Train an activity contrast by protecting the poorer of two opposing calls.

A row represents one compound and a canonically ordered receptor pair at
one endpoint. All columns are signed left-minus-right contrasts. Fitting
requires measured choices for two compounds with opposite preferences.
Scoring requires only one query. No assay roster is needed at inference.
"""

from __future__ import annotations

import numpy as np


def _matrix(margins):
    raw = np.asarray(margins, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] == 0 or not np.isfinite(raw).all():
        raise ValueError("expected a finite row-by-feature margin matrix")
    return 4.0 * np.tanh(raw / 4.0)


def _array(x, n, name):
    x = np.asarray(x, dtype=np.float64)
    if x.shape != (n,) or not np.isfinite(x).all():
        raise ValueError(f"{name} must be a finite vector of length {n}")
    return x


def _weights(values, n):
    w = np.ones(n) if values is None else _array(values, n, "weights")
    if np.any(w < 0) or not (0 < w.sum() < np.inf):
        raise ValueError("weights must be nonnegative and have positive total mass")
    return w / w.sum()


def correct(margins, coefficients, general=None):
    """Return the fitted correction, optionally added to a General margin.

    In the eight-feature experiment the contrasts are the local kernel,
    twice the protein transfer residual, the censored kernel update, two
    dose ensembles (exact then interval), and three historical receptor
    summaries (mean potency, log active odds, log observation count).
    General is a left-minus-right log score difference on its native scale.
    """
    x = _matrix(margins)
    v = x @ _array(coefficients, x.shape[1], "coefficients")
    return v if general is None else _array(general, len(x), "general") / 3.0 + v


def fit_worst(
    margins,
    labels,
    opposites,
    prior,
    *,
    row_weight=None,
    pair_weight=None,
    penalty=0.035,
    temperature=2.5,
    limit=20_000,
    seed=1337,
):
    """Fit a regularised calibration layer from out-of-fold historical predictions.

    labels are +1 or -1 (left preferred or right preferred). Pass pairs of
    row indices (positive, negative) in opposites. Use different compounds
    measured at the same endpoint against the same two targets. Construct
    those pairs *inside* each training split. The caller determines whether
    to also require the same study. No unmeasured pair should be included.

    For the historical model, weight each study equally, each ligand panel
    equally within a study and each row equally within a panel. Give each
    endpoint/receptor pair with reversals equal total pair weight. Set a
    unit prior on the exact dose ensemble and zero on all other features.
    """
    from scipy.optimize import minimize
    from scipy.special import expit

    x = _matrix(margins)
    y = _array(labels, len(x), "labels")
    prior = _array(prior, x.shape[1], "prior")
    pairs = np.asarray(opposites)
    if not np.all(np.abs(y) == 1):
        raise ValueError("every row must have an observed preference of +1 or -1")
    if (
        pairs.ndim != 2
        or pairs.shape[1] != 2
        or not len(pairs)
        or not np.issubdtype(pairs.dtype, np.integer)
        or np.any(pairs < 0)
        or np.any(pairs >= len(x))
    ):
        raise ValueError("opposites must contain pairs of valid row indices")
    if (
        not np.isfinite(temperature)
        or temperature <= 0
        or not np.isfinite(penalty)
        or penalty <= 0
    ):
        raise ValueError("temperature and penalty must be positive")
    if not isinstance(limit, (int, np.integer)) or limit < 0:
        raise ValueError("limit must be a nonnegative integer")
    left, right = pairs.astype(np.intp, copy=False).T
    if not np.all(y[left] == 1) or not np.all(y[right] == -1):
        raise ValueError("each pair must contain a positive row then a negative row")
    u = _weights(row_weight, len(x))
    v = _weights(pair_weight, len(pairs))
    if limit and len(pairs) > limit:
        take = np.random.default_rng(seed).choice(len(v), size=limit, replace=True, p=v)
        left, right, v = left[take], right[take], np.full(limit, 1.0 / limit)

    def objective(w):
        delta = w - prior
        score = x @ w
        choice = -score * y
        a, b = score[left], -score[right]
        order = -(a + b)
        worst = (
            np.logaddexp(-temperature * a, -temperature * b) - np.log(2.0)
        ) / temperature
        loss = (
            0.5 * penalty * (delta @ delta)
            + 0.2 * (u @ np.logaddexp(0.0, choice))
            + 0.1 * (v @ np.logaddexp(0.0, order))
            + 0.7 * (v @ np.logaddexp(0.0, worst))
        )
        # More of the gradient reaches the smaller signed margin.
        alpha = expit(temperature * (b - a))
        common = -0.1 * v * expit(order)
        focus = -0.7 * v * expit(worst)
        g = -0.2 * u * y * expit(choice)
        g += np.bincount(left, common + focus * alpha, minlength=len(x))
        g -= np.bincount(right, common + focus * (1.0 - alpha), minlength=len(x))
        return loss, x.T @ g + penalty * delta

    fit = minimize(
        objective,
        prior,
        method="L-BFGS-B",
        jac=True,
        options={"ftol": 1.0e-11, "maxiter": 80},
    )
    if not fit.success:
        raise RuntimeError(str(fit.message))
    return fit.x
