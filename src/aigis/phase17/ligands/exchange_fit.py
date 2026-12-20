"""Molecular nominations, with query-specific intercepts conditioned out."""

from __future__ import annotations

import numpy as np

from .challenger import conditional_derivatives

VARIANTS = ("chemistry", "binary", "conditioned", "balanced")


def feature_names(columns, mode):
    if mode not in VARIANTS:
        raise ValueError(mode)
    names = sorted(k for k in columns if mode != "chemistry" or not k.startswith("m_"))
    if not names:
        raise ValueError("No candidate descriptors")
    return names


def data(columns, rows, names):
    x = np.stack([columns[k][rows] for k in names], -1).astype("f", copy=False)
    if x.ndim != 3 or not np.isfinite(x).all():
        raise ValueError("Expected finite query x target x field")
    return np.ascontiguousarray(x.reshape(-1, len(names)))


def fit(columns, rows, membership, available, mode, *, seed=17107, rounds=80):
    import lightgbm as lgb

    names = feature_names(columns, mode)
    params = {
        "objective": "binary",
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
    if mode != "binary":
        count = (membership[rows] * available[rows]).sum(1)
        rows = rows[(count > 0) & (count < available[rows].sum(1))]
        ref = membership[rows]
        ok = available[rows]

        per_query = None
        if mode == "balanced":
            # Total diagonal curvature at the uniform set distribution.
            length = ok.sum(1).astype(float)
            positives = (ref * ok).sum(1).astype(float)
            curvature = positives * (length - positives) / length
            per_query = (curvature.mean() / curvature)[:, None]

        def likelihood(logits, dataset):
            g, h = conditional_derivatives(logits.reshape(ref.shape), ref, ok)
            if per_query is not None:
                g, h = g * per_query, h * per_query
            return g.ravel(), h.ravel()

        params["objective"] = likelihood
    if len(rows) == 0:
        raise ValueError("Insufficient supervision")
    train = lgb.Dataset(
        data(columns, rows, names),
        label=membership[rows].ravel(),
        weight=available[rows].ravel().astype("f"),
        feature_name=names,
    )
    return lgb.train(params, train, num_boost_round=rounds)


def predict(model, columns, rows, mode):
    names = feature_names(columns, mode)
    if model.feature_name() != names:
        raise ValueError("Descriptor mismatch")
    raw = model.predict(data(columns, rows, names), raw_score=True, num_threads=1)
    return raw.reshape(len(rows), -1).astype("f")
