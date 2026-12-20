"""Fit a target score with binary and quantitative within-study preferences.

Callers must split and exclude data before building the molecular kernels.
The held candidate coordinates and their labels only enter training or
evaluation. Once fitted the score can be applied to any target ID in the
reference, independent of the other targets in the same query.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

from .dose_profile import collapse
from .paired_response import learn, weights
from .whole_dose import rescue


def panels(events):
    """Yield query and target axes plus signed comparisons for calibration.

    Supply sorted events with zero-based donor IDs indexing the calibration
    fingerprints. Each calibration molecule must come from a single paper.
    Binary contrasts use unanimous activity at 1,000 nM versus unanimous
    weakness at 10,000 nM. Tenfold contrasts require uncensored repeats
    within a factor of two. Different endpoints and assay kinds never mix.
    """
    cells, tags = collapse(events)
    roles = ("donor", "doc", "kind", "endpoint", "target")
    starts = np.zeros(len(events["doc"]), bool)
    starts[0] = True
    for k in roles:
        starts[1:] |= events[k][1:] != events[k][:-1]
    head = np.flatnonzero(starts)
    activity = np.asarray(events["activity"], dtype="d")
    lo = np.minimum.reduceat(activity, head)
    hi = np.maximum.reduceat(activity, head)
    exact = np.logical_and.reduceat(events["bound"] == 0, head)
    stable = exact & ((hi - lo) <= np.log10(2) + 1.0e-12)
    potency = np.add.reduceat(activity, head) / np.diff(np.r_[head, len(activity)])
    rows, back = np.unique(
        np.column_stack([cells["donor"], cells["target"]]), axis=0, return_inverse=True
    )
    back = back.reshape(-1)
    if np.any(
        (cells["donor"][1:] == cells["donor"][:-1]) & (cells["doc"][1:] != cells["doc"][:-1])
    ):
        raise ValueError("Associate each calibration molecule with one study")
    new = np.zeros(len(head), bool)
    new[0] = True
    for k in roles[:-1]:
        new[1:] |= cells[k][1:] != cells[k][:-1]
    bound = np.r_[np.flatnonzero(new), len(head)]
    collect = {"binary": [], "tenfold": []}
    for u, v in itertools.pairwise(bound):
        if v - u < 2:
            continue
        j = np.arange(u, v)
        strong = j[tags[j, 3] > 0]
        weak = j[tags[j, 4] > 0]
        if len(strong) and len(weak):
            collect["binary"].append(
                np.column_stack([np.repeat(strong, len(weak)), np.tile(weak, len(strong))])
            )
        keep = j[stable[j]]
        if len(keep) >= 2:
            p = potency[keep]
            pos, neg = np.nonzero(p[None, :] - p[:, None] >= 1.0 - 1.0e-12)
            if len(pos):
                collect["tenfold"].append(np.column_stack([keep[pos], keep[neg]]))
    tasks = {}
    for name, pieces in collect.items():
        if not pieces:
            continue
        a, b = np.vstack(pieces).T
        tasks[name] = {
            "left": back[a],
            "right": back[b],
            "query": cells["donor"][a],
            "doc": cells["doc"][a],
            "endpoint": cells["endpoint"][a],
            "kind": cells["kind"][a],
        }
    return rows[:, 0], rows[:, 1], tasks


@dataclass(frozen=True)
class ProfileScore:
    """A calibrated ordering utility. Values are not concentrations or probabilities."""

    channel: str
    coefficients: np.ndarray

    @classmethod
    def fit(cls, profiles, tasks, *, channel="views_thresholds", ridge=None):
        """Apply equal total weight to each task, study and molecule in turn."""
        if not tasks:
            raise ValueError("No within-study contrasts")
        for name in tasks:
            if name not in ("binary", "tenfold"):
                raise ValueError("Unknown training contrast")
        u, v = [np.concatenate([task[k] for task in tasks.values()]) for k in ("left", "right")]
        w = np.concatenate([weights(task["doc"], task["query"]) for task in tasks.values()])
        x = rescue(profiles)[channel]
        if ridge is None:
            ridge = 0.015 if channel.startswith("views_") else 0.003
        return cls(channel, learn(x, u, v, w, ridge=ridge))

    def predict(self, profiles):
        x = rescue(profiles)[self.channel]
        if self.coefficients.shape != (x.shape[1],) or not np.isfinite(self.coefficients).all():
            raise ValueError("Calibration and requested profiles differ")
        return x @ self.coefficients


def evaluate(scores, tasks):
    """Credit ties at one half and weight compounds equally within each study."""
    score = np.asarray(scores)
    if score.ndim != 1 or not np.isfinite(score).all():
        raise ValueError("Expected finite scores")
    result = {}
    for label, task in tasks.items():
        gap = score[task["left"]] - score[task["right"]]
        result[label] = float(
            weights(task["doc"], task["query"]) @ ((gap > 0) + 0.5 * (gap == 0))
        )
    return result
