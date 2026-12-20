"""Cardinality-balanced comparison of candidate-set classifiers."""

import numpy as np

from .challenger import conditional_derivatives
from .exchange_fit import data, feature_names


def fit(columns, rows, membership, *, macro=False, seed=17107, rounds=64):
    """Condition on the training count and optionally equalise each row's null curvature.

    Reference sizes affect training alone. With equal scores and d selected
    targets from k, the trace of the conditional Hessian is d(k-d)/k.
    Balancing divides by that trace and multiplies by its training mean.
    """
    import lightgbm as lgb

    names = feature_names(columns, "conditioned")
    if membership.ndim != 2 or not np.all(np.isin(membership[rows], [0, 1])):
        raise ValueError("Use a binary reference candidate set")
    count = membership[rows].sum(1)
    rows = rows[(count > 0) & (count < membership.shape[1])]
    if not len(rows):
        raise ValueError("No informative training rows")
    y = membership[rows]
    ok = np.ones_like(y, bool)
    count = y.sum(1, dtype="d")
    multiplier = np.ones((len(rows), 1))
    if macro:
        unit = count * (y.shape[1] - count) / y.shape[1]
        multiplier = (unit.mean() / unit)[:, None]

    def objective(logits, dataset):
        g, h = conditional_derivatives(logits.reshape(y.shape), y, ok)
        return (g * multiplier).ravel(), (h * multiplier).ravel()

    params = {
        "objective": objective,
        "verbosity": -1,
        "num_leaves": 15,
        "learning_rate": 0.075,
        "max_bin": 63,
        "lambda_l2": 1.0,
        "min_data_in_leaf": 48,
        "num_threads": 1,
        "force_col_wise": True,
        "seed": seed,
        "deterministic": True,
        "metric": "None",
    }
    matrix = lgb.Dataset(
        data(columns, rows, names),
        label=y.ravel(),
        weight=ok.ravel().astype("f"),
        feature_name=names,
    )
    return lgb.train(params, matrix, num_boost_round=rounds)
