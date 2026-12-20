"""Fit local and molecular-series evidence models on supplied development data.

Callers supply the training split and frozen molecular predictions. Evaluation rows
must be removed before calling this module. No model weights or labels are shipped.
"""

from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import softmax

from .evidence import LOCAL, RELATIONS, local_design
from .series import DEPTH, TARGETS, pair_table


def _outcomes(positive, weak, n):
    observed = []
    for y in (positive, weak):
        a = csr_matrix(y, dtype="f")
        a.sum_duplicates()
        a.eliminate_zeros()
        if a.shape != (n, TARGETS) or np.any(a.data != 1):
            raise ValueError("Expected one binary interaction matrix per outcome")
        observed.append(a)
    if observed[0].multiply(observed[1]).nnz:
        raise ValueError("Resolve contradictory target labels before fitting")
    return tuple(observed)


def _inside(x, t):
    if (
        t.shape != (x.shape[0], 32)
        or t.dtype.kind not in "iu"
        or np.any(t < 0)
        or np.any(t >= TARGETS)
    ):
        raise ValueError("Expected 32 valid candidates per molecule")
    return (
        np.asarray(x[np.arange(len(t)).repeat(32), t.ravel()])
        .reshape(t.shape)
        .astype("f")
    )


def _receiver_rows(name, z, positive, weak, seed):
    pos = _inside(positive, z["ids"])
    neg = _inside(weak, z["ids"])
    obs = pos + neg
    labels = {"record": obs, "weak": neg}.get(name, pos)
    selected = np.ones_like(pos, dtype=bool)
    offset = group = weight = None
    if name == "xe":
        selected[pos.sum(1) == 0] = False
        group = np.full(int(selected[:, 0].sum()), 32)
    else:
        if name == "cond":
            selected = obs > 0
            weight = np.broadcast_to(
                np.maximum(obs.sum(1, keepdims=True), 1.0) ** -0.38, obs.shape
            ).copy()
        else:
            # Sample only the unreported, low-ranked tail. These are ranking
            # negatives, never examples of measured weak response.
            rate = {
                "active": 0.26,
                "weak": 0.1,
                "record": 0.29,
                "cost": 0.13,
                "resid": 0.28,
            }[name]
            force = (z["leaderpos"] < 10) | (z["priorpos"] < 10) | (obs > 0)
            selected = force | (np.random.default_rng(seed).random(obs.shape) < rate)
            weight = np.where(force, 1.0, 1.0 / rate)
            count = np.diff(positive.indptr).clip(1)
            if name == "cost":
                weight *= np.where(neg, 4.8, 1.0) * np.where(
                    pos, count[:, None] ** (-0.5), 1.0
                )
            if name == "active":
                weight *= count[:, None] ** (-0.25)
            if name == "resid":
                prior = 0.67 * z["prior"] + 0.33 * z["leader"]
                order = 0.61 * z["front"] + 0.39 * z["initial"]
                offset = (0.86 * prior + 0.19 * order)[selected]
        weight = weight[selected].astype("f")
        if len(weight):
            weight /= weight.mean()
    if not selected.any():
        raise ValueError(f"No eligible observations for {name}")
    return selected, labels[selected], weight, offset, group


def fit_receivers(destination, z, support, positive, weak, *, seed=82354, threads=3):
    """Fit seven local models on the caller's training subset."""
    import lightgbm as lgb

    pos, neg = _outcomes(positive, weak, len(z["ids"]))
    cols, features = local_design(z, support)
    folder = Path(destination)
    folder.mkdir(exist_ok=False, parents=True)
    out = {}
    for name in LOCAL:
        params = {
            "num_threads": threads,
            "force_col_wise": True,
            "verbosity": -1,
            "max_bin": 97,
            "num_leaves": 23,
            "min_data_in_leaf": 64,
            "objective": "binary",
            "metric": "None",
            "learning_rate": 0.048,
            "feature_fraction": 0.81,
            "bagging_fraction": 0.87,
            "bagging_freq": 1,
            "extra_trees": False,
            "lambda_l1": 0.09,
            "lambda_l2": 2.3,
            "seed": seed,
            "deterministic": True,
        }
        if name == "xe":
            params.update(objective="rank_xendcg", learning_rate=0.053)
        if name == "cond":
            params.update(
                num_leaves=15, min_data_in_leaf=63, learning_rate=0.037, lambda_l2=4.0
            )
        if name == "resid":
            params.update(learning_rate=0.04, num_leaves=17, lambda_l2=3.4)
        ix, y, weight, offset, group = _receiver_rows(name, z, pos, neg, seed)
        data = lgb.Dataset(
            features[ix],
            label=y,
            weight=weight,
            group=group,
            init_score=offset,
            feature_name=cols,
        )
        model = lgb.train(params, data, num_boost_round=181)
        out[name] = folder / f"{name}.lgb"
        model.save_model(str(out[name]))
    return out


def _pair_labels(z, groups, graph, pos, neg):
    neighbours = np.asarray(graph[0])
    n = pos.shape[0]
    if (
        neighbours.shape != (n, DEPTH)
        or neighbours.dtype.kind not in "iu"
        or neighbours.min() < 0
        or neighbours.max() >= n
    ):
        raise ValueError("A complete within-training graph is required")
    q = np.repeat(np.arange(n), DEPTH)
    d = neighbours.ravel()
    if np.any(q == d) or np.shape(groups) != (n,):
        raise ValueError(
            "Training pairs must link different queries with aligned component labels"
        )

    def overlap(y, x):
        values = np.zeros(len(q), "f")
        for i in range(0, len(q), 160000):
            sl = slice(i, i + 160000)
            values[sl] = np.ravel(y[q[sl]].multiply(x[d[sl]]).sum(1))
        return values

    measured = pos + neg
    same = overlap(pos, pos)
    pair = overlap(measured, measured)
    disagree = overlap(neg, pos)
    donors = csr_matrix(
        (
            softmax(0.88 * z["initial"], 1).ravel(),
            (np.arange(n).repeat(32), z["ids"].ravel()),
        ),
        shape=pos.shape,
    )
    trial = same + disagree
    return {
        "component": (groups[q] == groups[d]).astype("f"),
        "measure": (pair > 0).astype("f"),
        "active": (same > 0).astype("f"),
        "conditional": np.where(trial > 0, same / trial.clip(1), -1.0),
        "risk": overlap(neg, donors),
    }


def fit_edges(
    destination, z, fingerprints, groups, graph, positive, weak, kernel, *, threads=2
):
    """Fit pair models. The group identifier is a supervision label, never an inference input."""
    import lightgbm as lgb

    n = len(z["ids"])
    pos, neg = _outcomes(positive, weak, n)
    targets = _pair_labels(z, np.asarray(groups), graph, pos, neg)
    pairs = pair_table(z, fingerprints, graph)
    x = kernel.pairs(pairs, 0, n).reshape(n * DEPTH, 52)
    folder = Path(destination)
    folder.mkdir(exist_ok=False, parents=True)
    rng = np.random.default_rng(8210)
    nearest = np.arange(len(x)) % DEPTH < 6
    keep = nearest | (rng.random(len(x)) < 0.235)
    weight = np.where(nearest, 0.235, 1.0)
    out = {}
    for name in RELATIONS:
        fractional = name in ("risk", "conditional")
        y = targets[name]
        use = keep & (y >= 0)
        if not use.any():
            raise ValueError(f"No eligible training pairs for {name}")
        params = {
            "objective": "cross_entropy" if fractional else "binary",
            "metric": "None",
            "verbosity": -1,
            "num_leaves": 13,
            "learning_rate": 0.069,
            "max_bin": 68,
            "num_threads": threads,
            "min_data_in_leaf": 155,
            "bagging_freq": 1,
            "bagging_fraction": 0.85,
            "feature_fraction": 0.85,
            "seed": 6311,
            "lambda_l2": 6.0,
            "force_col_wise": True,
            "deterministic": True,
        }
        data = lgb.Dataset(x[use], label=y[use], weight=weight[use])
        model = lgb.train(params, data, num_boost_round=66 if fractional else 96)
        out[name] = folder / f"{name}.lgb"
        model.save_model(str(out[name]))
    return out
