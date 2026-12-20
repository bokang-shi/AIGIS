"""LightGBM margin, conditional response and family experts."""

from __future__ import annotations

from pathlib import Path

import numpy as np


MARGINS = ("plain", "active", "late", "response")
FAMILY = (
    "with_bio",
    "first",
    "support",
    "response",
    "lambda",
    "middle",
    "record",
    "prior",
)


def tree_files(directory, fold=None):
    path = Path(directory)
    for family, arms in (("margin", MARGINS), ("family", FAMILY)):
        for arm in arms:
            if fold is None:
                yield (family, arm), path / f"{family}_{arm}.lgb"
            else:
                sub = "calibration/full" if family == "margin" else "families"
                yield (family, arm), path / sub / f"{arm}_{fold}.lgb"


def offset(family, arm, values):
    if family == "margin":
        key = {"plain": "anchor", "late": "order", "response": "measured"}.get(arm)
    elif arm == "support":
        return 0.5 * values["prior"] + 0.5 * values["leader"]
    else:
        key = {
            "first": "initial",
            "response": "measured",
            "lambda": "order",
            "middle": "prior",
            "prior": "initial",
        }.get(arm)
    return None if key is None else values[key]


class Trees:
    def __init__(self, directory, fold=None):
        import lightgbm as lgb

        self.models = {}
        for key, path in tree_files(directory, fold):
            if not path.is_file():
                raise FileNotFoundError(path)
            self.models[key] = lgb.Booster(model_file=str(path))

    def predict(self, panel):
        """The boosters store residual logits. Restore each original training offset."""
        valid = panel.valid
        names = {"margin": panel.base_names, "family": tuple(panel.fields)}
        scores = {}
        values = {k: v[valid] for k, v in panel.fields.items()}
        for name, keys in names.items():
            x = np.column_stack([values[k] for k in keys]).astype(
                np.float32, copy=False
            )
            if not np.isfinite(x).all():
                raise ValueError("Non-finite interaction feature")
            for (kind, arm), model in self.models.items():
                if kind != name:
                    continue
                if model.feature_name() != list(keys):
                    raise ValueError(f"Incompatible {kind}/{arm} feature schema")
                pred = model.predict(x, raw_score=True, num_threads=1)
                if name == "family":
                    pred = pred.astype(np.float32)
                base = offset(kind, arm, values)
                if base is not None:
                    pred += base
                scores[kind + "_" + arm] = pred.astype(np.float32)

        score = scores["family_with_bio"]
        core = scores["margin_active"]
        scores["admission"] = (
            0.33 * score
            + 0.19 * core
            + 0.22 * scores["family_support"]
            + 0.19 * scores["family_middle"]
            + 0.07 * values["prior"]
        )
        scores["order"] = (
            0.33 * scores["family_first"]
            + 0.24 * score
            + 0.14 * core
            + 0.14 * scores["family_lambda"]
            + 0.15 * scores["family_prior"]
        )
        return scores
