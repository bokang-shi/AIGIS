"""Fit an active, observed and measured-response ranker on a disjoint calibration tranche."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import log_expit

from .slates import Slate


def labels(slate, record, keys, targets=2637):
    """No unreported cell enters the conditional pharmacology fit."""
    pos = np.zeros((len(keys), targets + 1), bool)
    neg = np.zeros_like(pos)
    i, _e, t, y = record.T
    back = np.full(max(int(i.max()), int(keys.max())) + 1, -1, np.int32)
    back[keys] = np.arange(len(keys))
    for view, value in ((pos, 1), (neg, 0)):
        take = (back[i] >= 0) & (y == value)
        view[back[i[take]], t[take]] = True
    if np.any(pos & neg):
        raise ValueError("Resolve conflicting activity in advance")
    ix = np.arange(len(keys))[:, None]
    return pos[ix, slate.ids], neg[ix, slate.ids]


def create(blocks):
    n = 0
    s = None
    for idx, k, panel, total in blocks:
        if n != idx or k <= idx:
            raise ValueError("Non-contiguous predictions")
        if s is None:
            s = Slate(
                np.empty((total, panel.ids.shape[1]), "i2"),
                panel.names,
                np.empty((total, *panel.x.shape[1:]), "f"),
            )
        if panel.names != s.names:
            raise ValueError("Mismatched columns")
        s.ids[idx:k] = panel.ids
        s.x[idx:k] = panel.x
        n = k
    if s is None or n != len(s.ids):
        raise ValueError("Incomplete score set")
    return s


def scale(z, valid):
    v = np.where(valid, z, -1.0e4)
    return np.clip(v + np.sort(-v, axis=1)[:, 9:10], -12.0, 12.0)


def select(ids, admit, score, width=10):
    if (
        not np.isfinite(admit).all()
        or not np.isfinite(score).all()
        or ((ids >= 0).sum(1) < width).any()
    ):
        raise ValueError("Check the ranking inputs")
    rank = np.argsort(-np.where(ids >= 0, admit, -1.0e8), axis=1, kind="stable")[
        :, :width
    ]
    v = np.take_along_axis(score, rank, 1)
    ix = np.take_along_axis(rank, np.argsort(-v, axis=1, kind="stable"), 1)
    return np.take_along_axis(ids, ix, 1), ix, np.take_along_axis(score, ix, 1)


def recipe(name):
    return {
        "anchor": (0.0, 0.0, 0.0),
        "adjusted": (0.44, 0.26, 0.32),
        "relative": (0.79, 0.50, 0.16),
        "wide": (0.88, 0.74, 0.03),
        "strict": (0.62, 0.21, 0.74),
        "independent": (1.0, 1.0, 0.0),
    }[name]


def blend(slate, raw, entry, priority, weak):
    mask = slate.valid

    def u(key):
        return scale(raw[key], mask)

    a = slate.field("anchor")
    b = slate.field("order")
    conditional = raw["conditional"]
    negative = raw["weak"] - raw["observed"]
    latent = scale(raw["observed"] + log_expit(conditional), mask)
    attraction = 0.63 * u("active") + 0.18 * latent + 0.19 * u("rank")
    transfer = 0.75 * u("residual") + 0.25 * attraction
    change = log_expit(conditional).clip(-3.0, 0.0) + 0.25 * np.maximum(
        -1.0, np.minimum(-negative, 2.0)
    )
    accepted = (
        (1.0 - entry) * scale(a, mask)
        + entry * (0.68 * attraction + 0.32 * transfer)
        + weak * change
    )
    ordering = (
        (1.0 - priority) * scale(b, mask)
        + priority * (0.52 * transfer + 0.28 * attraction + 0.20 * u("rank"))
        + 0.12 * weak * change
    )
    return accepted, ordering


def fields(cols, ablation):
    if ablation not in ("all", "witness", "no_update", "responses", "molecule"):
        raise ValueError("Unknown ablation")
    core = (
        "mol_",
        "graph_",
        "history_",
        "attention_",
        "state_",
        "adjust_",
        "programme_",
        "sequence_",
    )
    return [
        j
        for j, k in enumerate(cols)
        if (
            ablation == "all"
            or ablation == "witness"
            and not k.startswith(core)
            or ablation == "molecule"
            and k.startswith(core)
            or ablation == "no_update"
            and not k.startswith(("adjust_", "programme_", "mol_", "graph_"))
            or ablation == "responses"
            and (
                not k.startswith(("adjust_", "programme_"))
                or k.endswith(("_dose", "_shift", "_profile", "_lane"))
            )
        )
    ]


@dataclass
class Calibrator:
    columns: tuple
    models: dict

    @classmethod
    def fit(
        cls, slate, positive, weak, *, ablation="all", seed=4187, threads=3, names=None
    ):
        import lightgbm as lgb

        models = {}
        fields0 = fields(slate.names, ablation)
        heads = names or (
            "active",
            "observed",
            "conditional",
            "weak",
            "residual",
            "rank",
        )
        use = slate.valid
        x = np.ascontiguousarray(slate.x[use][:, fields0], dtype="f")
        for j, name in enumerate(heads):
            pars = {
                "objective": "binary",
                "verbosity": -1,
                "num_leaves": 12,
                "min_data_in_leaf": 55,
                "max_bin": 63,
                "learning_rate": 0.073,
                "feature_fraction": 0.72,
                "bagging_fraction": 0.92,
                "bagging_freq": 1,
                "lambda_l2": 8.0,
                "num_threads": threads,
                "force_col_wise": True,
                "seed": seed + 31 * j,
            }
            y = positive
            kw = {}
            nround = 76
            features = x
            if name == "rank":
                pars.update(
                    objective="lambdarank",
                    lambdarank_truncation_level=12,
                    lambdarank_norm=False,
                )
                kw.update(group=use.sum(1))
                nround = 60
            elif name == "conditional":
                valid = (positive | weak)[use]
                features = x[valid]
                y = positive[use][valid]
                pars.update(num_leaves=7, min_data_in_leaf=38)
                nround = 58
            elif name == "observed":
                y = positive | weak
            elif name == "weak":
                y = weak
            elif name == "residual":
                pars.update(boost_from_average=False, num_leaves=9)
                kw.update(init_score=slate.field("anchor")[use])
                nround = 56
            elif name != "active":
                raise KeyError(name)
            data = lgb.Dataset(
                features, label=(y[use] if y.ndim == 2 else y).astype("i4"), **kw
            )
            models[name] = lgb.train(pars, data, num_boost_round=nround)
            del data, features
        return cls(tuple(slate.names[j] for j in fields0), models)

    def score(self, slate, threads=2):
        ix = [slate.names.index(k) for k in self.columns]
        x = np.ascontiguousarray(slate.x[slate.valid][:, ix], dtype="f")
        results = {}
        for k, m in self.models.items():
            z = np.zeros(slate.ids.shape, "f")
            z[slate.valid] = m.predict(x, raw_score=True, num_threads=threads)
            if k == "residual":
                z += slate.field("anchor")
            results[k] = z
        return results

    def save(self, path):
        p = Path(path)
        p.mkdir(exist_ok=True, parents=True)
        if (p / "columns.json").exists():
            raise FileExistsError(p)
        for k, m in self.models.items():
            tmp = p / (k + ".part")
            m.save_model(str(tmp))
            tmp.replace(p / (k + ".lgb"))
        tmp = p / "columns.tmp"
        tmp.write_text(
            json.dumps({"columns": self.columns, "heads": list(self.models)}),
            encoding="utf-8",
        )
        tmp.replace(p / "columns.json")

    @classmethod
    def load(cls, path):
        import lightgbm as lgb

        p = Path(path)
        d = json.loads((p / "columns.json").read_text(encoding="utf-8"))
        return cls(
            tuple(d["columns"]),
            {k: lgb.Booster(model_file=str(p / (k + ".lgb"))) for k in d["heads"]},
        )
