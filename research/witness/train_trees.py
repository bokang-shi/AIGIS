"""Fit the four margin and eight family experts used by the selected policies."""

from dataclasses import dataclass
import gc

import numpy as np

from aigis.phase15.witness.features import candidates, families, extract
from aigis.phase15.witness.trees import tree_files, offset


@dataclass
class Table:
    x: np.ndarray
    names: tuple
    base: tuple
    active: np.ndarray
    weak: np.ndarray
    count: np.ndarray
    source: np.ndarray
    query: np.ndarray
    slot: np.ndarray
    held: np.ndarray


def training_table(batch, history, src, neighbors, *, fold=None, chunk=512):
    """Keep dense features in RAM; no persistent duplicated feature matrix."""
    n = len(batch)
    capacity = n * 46
    q = np.empty(capacity, np.int32)
    slot = np.empty(capacity, np.int16)
    y = np.empty(capacity, np.float32)
    w = np.empty_like(y)
    cursor = 0
    x = None
    for start in range(0, n, chunk):
        rows = np.arange(start, min(n, start + chunk))
        block = batch.take(rows)
        banks = tuple(u.take(rows) for u in neighbors)
        panel = families(
            candidates(
                block, history, banks, excluded_fold=-1 if fold is None else fold
            ),
            history,
        )
        valid = panel.valid
        index, ix = np.where(valid)
        region = slice(cursor, cursor + len(index))
        if x is None:
            names = tuple(panel.fields)
            base = panel.base_names
            x = np.empty((capacity, len(names)), np.float32)
        x[region] = panel.matrix(names)[valid]
        q[region] = rows[index]
        slot[region] = ix
        y[region] = extract(history.pos[rows], panel.ids)[valid]
        w[region] = extract(history.neg[rows], panel.ids)[valid]
        cursor += len(index)
    q = q[:cursor]
    held = np.zeros(len(q), bool) if fold is None else batch.fold[q] == fold
    return Table(
        x[:cursor],
        names,
        base,
        y[:cursor],
        w[:cursor],
        history.npos[q].astype(np.int64),
        src[q],
        q,
        slot[:cursor],
        held,
    )


def parameters(kind, arm, split, threads):
    """Split=4 is the new all-development fit; 0..3 reproduce the development seeds."""
    p = dict(
        num_threads=threads,
        verbosity=-1,
        force_col_wise=True,
        deterministic=True,
        objective="binary",
        min_data_in_bin=6,
        max_cat_to_onehot=4,
        metric="None",
        min_gain_to_split=0.035,
    )
    if kind == "margin":
        p.update(
            seed=12077 + 52373 + split * 79,
            learning_rate=0.062,
            max_bin=58,
            max_depth=5,
            num_leaves=12,
            lambda_l2=4.0,
            lambda_l1=0.12,
            min_data_in_leaf=55,
            feature_fraction=0.71,
        )
        if arm == "response":
            p.update(num_leaves=7, lambda_l2=7.5)
        return p, {"response": 78, "late": 98}.get(arm, 116)

    p.update(
        seed=12077 + 1247 + split * 59,
        max_bin=53,
        num_leaves=17,
        max_depth=6,
        feature_fraction=0.83,
        learning_rate=0.069,
        lambda_l2=3.5,
        lambda_l1=0.11,
        min_data_in_leaf=48,
    )
    if arm == "with_bio":
        p.update(feature_fraction=1.0)
    elif arm == "support":
        p.update(num_leaves=11)
    elif arm == "response":
        p.update(num_leaves=7, min_data_in_leaf=19, max_depth=4, lambda_l2=5.0)
    elif arm == "prior":
        p.update(
            num_leaves=10, learning_rate=0.061, feature_fraction=0.75, lambda_l2=4.0
        )
    elif arm == "lambda":
        p.update(
            objective="lambdarank",
            lambdarank_truncation_level=7,
            label_gain=[0, 1],
            num_leaves=14,
        )
    rounds = {"first": 124, "response": 96, "record": 106, "prior": 110, "lambda": 101}
    return p, rounds.get(arm, 115)


def task(table, kind, arm):
    count = table.count
    slot = table.slot
    train = ~table.held
    eligible = train & (count > 0)
    target = table.active
    observed = table.active + table.weak
    columns = {k: table.x[:, j] for j, k in enumerate(table.names)}
    if kind == "margin":
        weight = np.choose(table.source, [1.0, 3.0, 2.65]) / count.clip(1.0) ** 0.58
        if arm == "active":
            weight *= np.where(table.weak > 0, 1.6, 1.0)
        elif arm == "late":
            weight *= 0.2 + 2.0 * (slot < 5)
    else:
        weight = np.choose(table.source, [1.0, 2.3, 2.05]) / np.sqrt(count.clip(1))
        if arm == "with_bio":
            weight *= np.where(table.weak > 0, 1.45, 1.0)
        elif arm == "first":
            weight *= 0.43 + 1.7 * (slot < 2) + 0.70 * (slot < 4)
        elif arm == "support":
            weight *= (
                1.0 + 1.3 * (columns["support"] < 4.5) + 0.72 * (columns["simW"] < 0.35)
            )
        elif arm == "middle":
            weight *= np.where(table.weak > 0, 1.9, 1.0)
            weight *= np.where((slot > 1) & (slot < 20), 1.7, 0.8)
        elif arm == "record":
            target = observed
            eligible = train
        elif arm == "prior":
            eligible &= slot < 13
    if arm == "response":
        eligible = train & (observed > 0)
    group = (
        np.unique(table.query[eligible], return_counts=True)[1]
        if arm == "lambda"
        else None
    )
    base = offset(kind, arm, columns)
    weights = weight[eligible]
    names = table.base if kind == "margin" else table.names
    return dict(
        data=table.x[eligible, : len(names)],
        label=target[eligible].astype(np.int8),
        weight=weights / weights.mean(),
        group=group,
        feature_name=list(names),
        init_score=None if base is None else base[eligible],
    )


def fit(table, directory, *, fold=None, threads=1):
    import lightgbm as lgb

    records = {}
    for (kind, arm), path in tree_files(directory, fold):
        path.parent.mkdir(parents=True, exist_ok=True)
        params, steps = parameters(kind, arm, 4 if fold is None else fold, threads)
        key = f"{kind}_{arm}"
        if not path.is_file():
            data = lgb.Dataset(**task(table, kind, arm), params=params)
            model = lgb.train(params, data, num_boost_round=steps)
            tmp = path.with_suffix(".part")
            model.save_model(str(tmp))
            tmp.rename(path)
            del data
            print("fitted", key, model.current_iteration(), flush=True)
        else:
            model = lgb.Booster(model_file=str(path))
            if model.feature_name() != list(
                table.base if kind == "margin" else table.names
            ):
                raise ValueError(f"Incompatible saved booster {path.name}")
        records[key] = {"rounds": steps, "parameters": params}
        del model
        gc.collect()
    return records
