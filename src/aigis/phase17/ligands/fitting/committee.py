"""The three ranking heads on fixed molecular candidates.

Construct all three from one held scaffold split. The profile model sees
out-of-fold proposals while fitting. Final inputs use the same three heads
refit on the full training folds. target_count refers to the full catalogue.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Recipe:
    candidates: int
    rounds: int
    leaves: int
    rate: float
    objective: str


RECIPES = {
    "count": Recipe(32, 160, 36, 0.075, "cross_entropy"),
    "gain": Recipe(32, 167, 27, 0.075, "cross_entropy"),
    "plainrank": Recipe(36, 173, 43, 0.060, "lambdarank"),
}


def fields(name, observed, total_degree, target_count):
    """Only training rows may supply outcomes or the number of observed targets."""
    spec = RECIPES[name]
    y = np.asarray(observed[:, : spec.candidates], dtype="f")
    d = np.asarray(total_degree, dtype="f")
    if np.any((y != 0) & (y != 1)) or d.shape != (len(y),):
        raise ValueError("Expected a binary matrix and one total per query.")
    if np.any((d < np.maximum(1, y.sum(1))) | (d >= target_count)):
        raise ValueError("Invalid number of recorded associations.")
    if name == "gain":
        mcc = np.sqrt((target_count - 1.0) / (d * (target_count - d)))
        y = y * (0.36 + 0.39 * mcc + 0.25 / d)[:, None]
    return y


def fit_head(name, x, observed, total_degree, target_count, *, workers=1):
    import lightgbm as lgb

    spec = RECIPES[name]
    data = np.ascontiguousarray(x[:, : spec.candidates], dtype="f")
    y = fields(name, observed, total_degree, target_count)
    if data.shape[:2] != y.shape or y.shape[1] != spec.candidates:
        raise ValueError("Training arrays are misaligned or the slate is too small.")
    params = {
        "objective": spec.objective,
        "learning_rate": spec.rate,
        "num_leaves": spec.leaves,
        "min_data_in_leaf": 55,
        "lambda_l2": 5.0,
        "feature_fraction": 0.70,
        "bagging_fraction": 0.90,
        "bagging_freq": 3,
        "max_bin": 78,
        "num_threads": workers,
        "seed": 16444,
        "metric": "None",
        "force_col_wise": True,
        "verbosity": -1,
    }
    group = None
    if spec.objective == "lambdarank":
        params.update(lambdarank_truncation_level=12, lambdarank_norm=False)
        group = np.full(len(y), spec.candidates)
    dataset = lgb.Dataset(
        data.reshape(-1, data.shape[-1]),
        label=y.ravel(),
        group=group,
        init_score=np.zeros(y.size, dtype="f"),
        free_raw_data=True,
    )
    return lgb.train(params, dataset, num_boost_round=spec.rounds)


def predict_heads(heads: Mapping, x, *, workers=1):
    """Compute the raw count, weighted-gain and LambdaRank outputs for all 64."""
    if x.ndim != 3 or x.shape[1] != 64 or not np.all(np.isfinite(x)):
        raise ValueError("Expected dense [queries,64,features] inputs.")
    fields = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, x.shape[-1])
    return {
        name: heads[name]
        .predict(fields, raw_score=True, num_threads=workers)
        .astype("f")
        .reshape(x.shape[:2])
        for name in RECIPES
    }


def train_and_predict(x, observed, total_degree, target_count, folds, *, workers=1):
    """Output out-of-fold raw scores and three heads for disjoint prediction."""
    folds = np.asarray(folds)
    if folds.shape != (len(x),) or set(np.unique(folds)) != set(range(4)):
        raise ValueError("Assign every molecule to one of four group-held folds.")
    scores = {k: np.empty(x.shape[:2], dtype="f") for k in RECIPES}
    for k in range(4):
        train = folds != k
        models = {
            name: fit_head(
                name,
                x[train],
                observed[train],
                total_degree[train],
                target_count,
                workers=workers,
            )
            for name in RECIPES
        }
        raw = predict_heads(models, x[~train], workers=workers)
        for name in RECIPES:
            scores[name][~train] = raw[name]
    full = {
        name: fit_head(name, x, observed, total_degree, target_count, workers=workers)
        for name in RECIPES
    }
    return scores, full
