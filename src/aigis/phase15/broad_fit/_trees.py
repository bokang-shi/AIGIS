"""Fit each of the nineteen frozen Broad LightGBM corrections separately."""

from __future__ import annotations

import numpy as np

from ._inputs import BASE_TREES, STUDY_TREES, blocks, development_rows, labels, truth
from ._state import destination


def historical_threads(name):
    if name in BASE_TREES or name in {"gactive", "gentry", "gnoedge", "gpositive"}:
        return 5
    if name in {"sbio", "sdeep", "ssource"}:
        return 6
    return 4


def configuration(stem, threads=None):
    from .._stack.broadlearn import plan

    name, seed, num = stem.split("_")
    p = plan(name)
    if p["objective"] != "binary" or int(num) != max(p["checks"]):
        raise ValueError(f"Unrecognised selected tree configuration {stem}.")
    cfg = dict(
        objective=p["objective"],
        metric="None",
        seed=int(seed),
        feature_fraction=0.76,
        bagging_fraction=0.90,
        bagging_freq=1,
        num_leaves=p["leaves"],
        lambda_l2=p["reg"],
        num_threads=threads or historical_threads(name),
        deterministic=True,
        force_col_wise=True,
        min_data_in_leaf=p["size"],
        max_bin=103,
        verbosity=-1,
        learning_rate=p["rate"],
    )
    return name, p, cfg, int(num)


def row_weights(power, exponent):
    wt = power.clip(1).astype("d") ** (-exponent)
    return wt / wt.mean()


def design(root, lock, name, p, probe=False):
    """Gather one matrix of selected columns. Preserve row and candidate order."""
    from .._stack.broadlearn import features, initial

    grow = name not in BASE_TREES
    rows = development_rows(root, grow)
    if probe:
        rows = rows[:96]
    n = len(rows)
    nt = p["top"]
    ids = np.empty((n, nt), dtype="i2")
    prior = np.empty((n, nt), dtype="d") if p["init"] else None
    for start, ix, x, names in blocks(root, lock, grow, name in STUDY_TREES, n):
        if start == 0:
            selected = features(names, p["features"])
            columns = [str(names[j]) for j in selected]
            raw = np.empty((n, nt, len(columns)), "f")
        span = slice(start, start + len(ix))
        ids[span] = ix[:, :nt]
        raw[span] = np.take(x[:, :nt], selected, axis=2)
        if prior is not None:
            prior[span] = initial(x[:, :nt], names)
    y, power = labels(truth(root, rows), ids)
    weights = np.repeat(row_weights(power, p["exponent"]), nt)
    return dict(
        data=raw.reshape(n * nt, -1),
        label=y.ravel().astype("f"),
        weight=weights,
        feature_name=columns,
        init_score=prior.ravel() if prior is not None else None,
        free_raw_data=True,
    )


def train(root, lock, path, stem, threads=None, probe=False):
    import lightgbm as lgb

    name, p, cfg, rounds = configuration(stem, threads)
    data = lgb.Dataset(**design(root, lock, name, p, probe))
    model = lgb.train(cfg, data, num_boost_round=2 if probe else rounds)
    if probe:
        return model.num_trees()
    if model.num_trees() != rounds:
        raise ValueError(f"Broad tree fit stopped early for {stem}.")
    destination(path, lambda f: model.save_model(str(f)))


def verify(root, lock, path, stem, threads=None):
    import lightgbm as lgb

    from .._stack.broadlearn import features

    name, p, cfg, rounds = configuration(stem, threads)
    model = lgb.Booster(model_file=str(path))
    _, _, _, names = next(
        blocks(root, lock, name not in BASE_TREES, name in STUDY_TREES, 1)
    )
    selected = [str(names[j]) for j in features(names, p["features"])]
    if model.num_trees() != rounds or model.feature_name() != selected:
        raise ValueError(f"Wrong feature order or boosting rounds for {stem}.")
    for key, value in cfg.items():
        # LightGBM serialises the disabled metric as an empty list in some versions.
        if key != "metric" and model.params.get(key) != value:
            raise ValueError(
                f"{stem}: expected {key}={value}, found {model.params.get(key)}."
            )
