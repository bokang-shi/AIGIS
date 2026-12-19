"""Portable CPU forward passes for the broad and endpoint classifiers."""

from __future__ import annotations

import numpy as np
from scipy.special import expit

from ..expanded._engine import _operand, forward, load


def read_member(path):
    weights = load(path)
    for name in weights:
        if name.endswith(".weight") and weights[name].ndim == 2:
            weights[name] = _operand(weights[name])
    return weights


def _block(h, weights, prefix, linear, bn, *, activate=True):
    layer = f"{prefix}.{linear}."
    norm = f"{prefix}.{bn}."
    h = _operand(h) @ weights[layer + "weight"].T
    h = (h - weights[norm + "running_mean"]) / np.sqrt(weights[norm + "running_var"] + 1e-5)
    h = h * weights[norm + "weight"] + weights[norm + "bias"]
    return h * expit(h) if activate else h


def broad(features, weights, size):
    h = _block(features, weights, "stem", 0, 1)
    h = _block(h, weights, "stem", 4, 5)
    if "shortcut.0.weight" in weights:
        step = _block(h, weights, "shortcut", 0, 1)
        h = h + 0.4 * _block(step, weights, "shortcut", 4, 5, activate=False)
    logits = _operand(h) @ weights["head.weight"].T + weights["head.bias"]
    return logits.reshape(len(h), -1, size)


class Members:
    def __init__(self, root, settings, size):
        self.expanded = [read_member(root / name) for name in settings["endpoint_members"]]
        self.broad = [read_member(root / name) for name in settings["broad_members"]]
        self.size = size

    def predict(self, features):
        wide = [broad(features, weights, self.size) for weights in self.broad]
        endpoint = np.mean([forward(features, weights) for weights in self.expanded], axis=0)
        return wide, endpoint
