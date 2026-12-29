"""Experimental agreement calibration for established-target prediction.

The underlying calibrated kernel computes exactly the usual 112 candidates
and 213 input fields. Each omission's molecular scorer is augmented with
five heads learned from the same training rows. Joint Prediction also
discounts contacts predicted to have contradictory measured responses.
This module needs only the named frozen weights and the live input matrices.
"""
from __future__ import annotations

from copy import copy
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

MANIFEST = "186def8c1be32d72913d58ac23146363507bd000a3d5ec1e6eb7c21b0ae4bb03"
HEADS = ("seen", "active", "fraction", "conditional", "weak")
ROUNDS = 165


def manifest() -> dict:
    payload = Path(__file__).with_name("experimental.json").read_bytes()
    if sha256(payload).hexdigest() != MANIFEST:
        raise ValueError("The agreement model inventory does not match the release.")
    record = json.loads(payload)
    if record["rounds"] != ROUNDS or len(record["files"]) != 24:
        raise ValueError("Incomplete agreement model inventory.")
    return record


def _read(root: Path, name: str, files: dict, width: int):
    import lightgbm

    path = (root / name).resolve(strict=True)
    if not path.is_relative_to(root):
        raise ValueError("Model must reside under the agreement asset root.")
    data = path.read_bytes()
    if sha256(data).hexdigest() != files[name]:
        raise ValueError("Agreement weight checksum mismatch for " + name)
    model = lightgbm.Booster(model_str=data.decode("utf-8"))
    if model.num_feature() != width:
        raise ValueError("Incompatible agreement model feature axis.")
    return model


def _log_odds(p):
    q = np.clip(p, 1e-8, 0.9999999)
    return np.log(q) - np.log1p(-q)


def combine(original, probabilities):
    """Fuse three estimates of a documented active, with explicit weak risk."""
    p = probabilities
    conditional = p["conditional"]
    seen = p["seen"] * conditional
    fractional = p["fraction"] * conditional
    overall = _log_odds((seen + fractional + p["active"]) / 3.0)
    direction = 0.65 * original + 0.35 * _log_odds(fractional) - 1.3 * p["weak"]
    return 0.5 * direction + 0.5 * overall + 0.21 * np.log(conditional.clip(1e-5))


class _Molecular:
    def __init__(self, origin, heads):
        self.origin = origin
        self.heads = heads

    def num_feature(self):
        return self.origin.num_feature()

    def predict(self, matrix, *, num_threads, raw_score):
        if not raw_score or matrix.shape[1] != 213:
            raise ValueError("Expected a matrix of 213 molecular fields and raw margins.")
        original = self.origin.predict(matrix, num_threads=num_threads, raw_score=True)
        # Preserve the training pipeline's float32 boundary before the sigmoid.
        probabilities = {}
        for name, head in self.heads.items():
            raw = head.predict(matrix, num_threads=num_threads, num_iteration=ROUNDS, raw_score=True)
            probabilities[name] = expit(raw.astype(np.float32))
        result = combine(original, probabilities)
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite agreement margin.")
        return result


class _Reliability:
    def __init__(self, report, consistent):
        self.report = report
        self.consistent = consistent

    def predict(self, matrix, *, num_threads):
        if matrix.shape[1] != 96:
            raise ValueError("Expected a matrix of 96 peer fields.")
        old = self.report.predict(matrix, num_threads=num_threads).astype(np.float32)
        support = self.consistent.predict(matrix, num_threads=num_threads).astype(np.float32)
        return old * (0.45 + 0.55 * support)


def _roles(items):
    if set(items) != set(range(4)) and not (len(items) == 1 and set(items) <= set(range(4))):
        raise ValueError("Unsupported omission set.")


def molecular(calibrator, root: Path):
    """Return a private copy of the calibrated reader with new assigned heads."""
    root = Path(root).resolve(strict=True)
    record = manifest()
    _roles(calibrator.members)
    model = copy(calibrator)
    model.members = {}
    for k, (frequency, predictors) in calibrator.members.items():
        heads = {}
        for name in HEADS:
            path = f"models/native/nFactorA/{k}/{name}.txt"
            heads[name] = _read(root, path, record["files"], 213)
            if heads[name].current_iteration() < ROUNDS:
                raise ValueError("Agreement booster ended before the required iteration.")
        models = dict(predictors)
        models["assigned"] = _Molecular(predictors["assigned"], heads)
        model.members[k] = (frequency, models)
    return model


def contacts(chooser, root: Path):
    """Preserve contact candidates, owners, row order and single-voter fallback."""
    root = Path(root).resolve(strict=True)
    record = manifest()
    _roles(chooser.models)
    model = copy(chooser)
    model.models = {}
    for k, predictors in chooser.models.items():
        path = f"models/joint/jContactA/{k}/no_conflict.txt"
        consistent = _read(root, path, record["files"], 96)
        models = dict(predictors)
        models["reports"] = _Reliability(predictors["reports"], consistent)
        model.models[k] = models
    return model
