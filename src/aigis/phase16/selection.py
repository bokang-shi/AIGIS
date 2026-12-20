"""Choose one coherent ranked list per molecule using held-prediction comparisons."""

import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from .profiles import comparison_inputs

ROUTES = ("individual", "direct", "exchange", "protected")
CONTRASTS = tuple(combinations(range(len(ROUTES)), 2))


def decision(margins, rule="regret"):
    """Return the preferred action index for every query.

    One column per unordered pair. Positive means that the higher index wins.
    Penalise an action if it has a large loss against any alternative. The
    sum of all three margins also rewards consistent pairwise support.
    """
    scores = np.asarray(margins, dtype="f")
    if (
        scores.ndim != 2
        or scores.shape[1] != len(CONTRASTS)
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Expected six finite comparison margins")
    pair = np.zeros((len(scores), 4, 4), "f")
    for c, (i, j) in enumerate(CONTRASTS):
        pair[:, j, i] = scores[:, c]
        pair[:, i, j] = -scores[:, c]
    if rule == "regret":
        return (pair.min(2) + 0.15 * pair.sum(2)).argmax(1)
    if rule == "against":
        return np.where((pair[:, :, 3] > 0.055).any(1), pair[:, :, 3].argmax(1), 3)
    if rule == "consensus":
        return pair.sum(2).argmax(1)
    raise ValueError("Unknown decision rule")


def fit_comparison(x, gain, presentation, *, names, seed, threads=2, rounds=47):
    """Fit a binary classifier on signed changes in training utility.

    Supply only group-held predictions from the training archive. Repeated
    presentations re-form the unlabelled batches using a different partition.
    Equalise the sum of absolute changes across such presentations.
    """
    import lightgbm as lgb

    x, gain, presentation = map(np.asarray, (x, gain, presentation))
    if (
        x.shape != (len(gain), len(names))
        or gain.ndim != 1
        or gain.shape != presentation.shape
    ):
        raise ValueError("Misaligned policy training inputs")
    if not np.isfinite(x).all() or not np.isfinite(gain).all():
        raise ValueError("Non-finite decision input")
    keep = gain != 0.0
    groups = np.unique(presentation[keep], return_inverse=True)[1].ravel()
    if not keep.any():
        raise ValueError("All paired training outcomes agree")
    weights = np.abs(gain[keep]).astype("f")
    # Keep each presentation's reduction at the precision used to fit the forests.
    for group in np.unique(groups):
        use = groups == group
        weights[use] /= weights[use].sum()
    weights = (weights / weights.mean()).astype("f")
    obj = lgb.Dataset(
        x[keep],
        label=(gain[keep] > 0).astype("f"),
        weight=weights,
        feature_name=list(names),
    )
    settings = {
        "objective": "binary",
        "metric": "None",
        "num_threads": threads,
        "learning_rate": 0.055,
        "num_leaves": 8,
        "min_data_in_leaf": 160,
        "verbosity": -1,
        "lambda_l2": 13.0,
        "lambda_l1": 0.05,
        "feature_fraction": 0.74,
        "max_bin": 49,
        "deterministic": True,
        "force_col_wise": True,
        "seed": seed,
        "bagging_fraction": 0.80,
        "bagging_freq": 2,
    }
    return lgb.train(settings, obj, rounds)


def write_selector(path, ensembles, *, rule="regret"):
    """Export trained decision forests separately from the biological archives."""
    decision(np.zeros((1, 6)), rule)
    path = Path(path)
    if set(ensembles) != set(CONTRASTS) or any(not v for v in ensembles.values()):
        raise ValueError("Supply a fitted ensemble for every comparison")
    path.mkdir(exist_ok=False, parents=True)
    index = {}
    for i, j in CONTRASTS:
        values = []
        for k, model in enumerate(ensembles[i, j]):
            name = f"contrast_{i}{j}_{k}.lgb"
            model.save_model(str(path / name))
            values.append(hashlib.sha256((path / name).read_bytes()).hexdigest())
        index[f"{i}{j}"] = values
    spec = {"version": 1, "rule": rule, "hashes": index}
    (path / "selection.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")


class Selector:
    def __init__(self, path, *, threads=2):
        import lightgbm as lgb

        path = Path(path)
        spec = json.loads((path / "selection.json").read_text(encoding="utf-8"))
        if spec.get("version") != 1:
            raise ValueError("Unknown selector format")
        self.rule = spec["rule"]
        decision(np.zeros((1, 6)), self.rule)
        self.threads = threads
        self.models = {}
        for i, j in CONTRASTS:
            trees = []
            for k, digest in enumerate(spec["hashes"][f"{i}{j}"]):
                f = path / f"contrast_{i}{j}_{k}.lgb"
                if hashlib.sha256(f.read_bytes()).hexdigest() != digest:
                    raise ValueError(f"Damaged decision forest {f.name}")
                trees.append(lgb.Booster(model_file=str(f)))
            if not trees:
                raise ValueError("Missing decision model")
            self.models[i, j] = trees

    def margins(self, z, graph, orders):
        out = []
        for pair, names, x in comparison_inputs(z, graph, orders):
            estimates = []
            for tree in self.models[pair]:
                if tree.feature_name() != names:
                    raise ValueError("Mismatched policy feature order")
                p = tree.predict(x, num_threads=self.threads).astype("f") - 0.5
                estimates.append(p)
            # Two identical ordered predictions cannot differ in realised utility.
            out.append(np.where(x[:, -1] > 0, np.mean(estimates, axis=0), 0.0))
        return np.column_stack(out)

    def __call__(self, z, graph, orders):
        scores = self.margins(z, graph, orders)
        choice = decision(scores, self.rule)
        choice[graph[0][:, 0] < 0] = 0
        return choice
