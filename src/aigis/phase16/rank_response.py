"""Anchored, support-dependent calibration from cross-fitted source responses.

Supply all expert scores as vectors aligned with the training pairs. The
model never consults other queries when predicting a new pair. This ranker
accepts the frozen upstream predictor's three channels explicitly.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

BASE = (
    "joint",
    "selectivity",
    "pair",
    "receptor_distant",
    "permissive_distant",
    "receptor_high",
    "permissive_high",
    "uncentred",
    "alternative",
    "specific",
    "anchor_preference",
)
EXPERTS = ("pair", "joint", "selectivity", "uncentred")
SIDES = ("receptor", "permissive")
FIELDS = BASE + tuple(f"{name}_{axis}_distance" for name in EXPERTS for axis in SIDES)


def _matrix(channels):
    raw = {key: np.asarray(channels[key], dtype=float) for key in BASE}
    for axis in SIDES:
        similarity = np.asarray(channels[axis + "_distance"], dtype=float)
        for key in EXPERTS:
            raw[f"{key}_{axis}_distance"] = raw[key] * similarity
    x = np.column_stack([raw[key] for key in FIELDS])
    if x.shape[1] != len(FIELDS) or not np.isfinite(x).all():
        raise ValueError("Provide one finite value per score channel and example")
    return x


def _baseline(x, use_profile):
    if use_profile:
        return (
            x[:, FIELDS.index("pair")] + 0.70 * x[:, FIELDS.index("receptor_distant")]
        )
    return x[:, FIELDS.index("joint")]


@dataclass(frozen=True)
class RankFit:
    mean: np.ndarray
    scale: np.ndarray
    beta: np.ndarray
    base_profile: bool
    base_mean: float
    base_sd: float
    learned_sd: float
    learned_fraction: float = 0.70

    def predict(self, channels: Mapping[str, np.ndarray]):
        x = _matrix(channels)
        fixed = (_baseline(x, self.base_profile) - self.base_mean) / self.base_sd
        learned = np.clip((x - self.mean) / self.scale, -5.0, 5.0) @ self.beta
        return (
            self.learned_fraction * learned / self.learned_sd
            + (1.0 - self.learned_fraction) * fixed
        )


def _quality(y, p):
    """Mean of ROC area and average precision, with ties grouped."""
    order = np.argsort(-p, kind="stable")
    end = np.flatnonzero(np.r_[np.diff(p[order]) != 0.0, True])
    tp = y[order].astype(float).cumsum()[end]
    fp = 1.0 + end - tp
    if not tp[-1] or not fp[-1]:
        raise ValueError("Each calibration block needs both outcome classes")
    dp = np.diff(tp, prepend=0.0)
    dn = np.diff(fp, prepend=0.0)
    roc = np.sum(dn * (tp - 0.5 * dp)) / (tp[-1] * fp[-1])
    ap = np.sum(dp * tp / (1.0 + end)) / tp[-1]
    return (roc + ap) / 2.0


def _within(rows, y, axis):
    left, right, mass = [], [], []
    for item in np.unique(axis[rows]):
        part = rows[axis[rows] == item]
        active, weak = part[y[part] == 1], part[y[part] == 0]
        n = len(active) * len(weak)
        if not n:
            continue
        left.append(np.repeat(active, len(weak)))
        right.append(np.tile(weak, len(active)))
        mass.append(np.full(n, 1.0 / n))
    if not left:
        raise ValueError(
            "Calibration requires both classes for at least one matched group"
        )
    w = np.concatenate(mass)
    return np.concatenate(left), np.concatenate(right), w / w.sum()


def _pairs(labels, compound, target, fold):
    rng = np.random.default_rng(328191)
    groups = [[] for _ in range(3)]
    blocks = np.unique(fold)
    for block in blocks:
        rows = np.flatnonzero(fold == block)
        pos = rng.choice(rows[labels[rows] == 1], 6144)
        neg = rng.choice(rows[labels[rows] == 0], 6144)
        groups[0].append((pos, neg, np.full(len(pos), 1.0 / len(pos))))
        groups[1].append(_within(rows, labels, compound))
        groups[2].append(_within(rows, labels, target))
    left, right, weight = [], [], []
    for group, scale in zip(groups, (0.29, 0.48, 0.11)):
        for i, j, w in group:
            left.append(i)
            right.append(j)
            weight.append(w * scale / len(blocks))
    return np.concatenate(left), np.concatenate(right), np.concatenate(weight)


def fit_ranker(channels, labels, compound, target, fold):
    """Fit on one out-of-fold expert record per labelled training pair.

    Each block must hold out both molecular and protein clusters. The
    supplied joint, selectivity and anchor_preference channels must also
    be cross-fitted or come from models fitted outside this catalogue.
    """
    x = _matrix(channels)
    y = np.asarray(labels, dtype=float)
    compound, target = np.asarray(compound), np.asarray(target)
    _, fold, counts = np.unique(fold, return_inverse=True, return_counts=True)
    if (
        x.shape[0] != len(y)
        or y.shape != fold.shape
        or y.shape != compound.shape
        or y.shape != target.shape
        or not np.isin(y, (0.0, 1.0)).all()
    ):
        raise ValueError("Inconsistent source calibration data")
    candidates = [_baseline(x, True), _baseline(x, False)]
    quality = [
        np.mean([_quality(y[fold == k], v[fold == k]) for k in range(len(counts))])
        for v in candidates
    ]
    best = int(np.argmax(quality))
    fixed = candidates[best]
    m0, s0 = float(fixed.mean()), float(fixed.std())
    if s0 <= 0.0:
        raise ValueError("The calibration anchor has zero variance")
    fixed = (fixed - m0) / s0
    mean, scale = x.mean(0), np.maximum(x.std(0), 1.0e-12)
    z = np.clip((x - mean) / scale, -5.0, 5.0)
    positive, negative, mass = _pairs(y, compound, target, fold)
    point = 1.0 / counts[fold]
    point *= 0.12 / point.sum()
    bias = np.log(y.mean() / (1.0 - y.mean()))
    leading = {"joint", "selectivity", "pair"}
    penalty = 0.002 * np.array([1.0 if name in leading else 1.65 for name in FIELDS])
    bounds = [(0.0, 3.0) if name in leading else (-1.25, 1.25) for name in FIELDS]

    def objective(beta):
        score = z @ beta
        value = score + bias
        difference = score[negative] - score[positive]
        residual = score - fixed
        loss = (
            mass @ np.logaddexp(0.0, difference)
            + point @ (np.logaddexp(0.0, value) - y * value)
            + 0.5 * beta @ (penalty * beta)
            + 0.095 * np.mean(residual**2)
        )
        grad_pair = mass * expit(difference)
        grad = (
            np.bincount(negative, grad_pair, minlength=len(y))
            - np.bincount(positive, grad_pair, minlength=len(y))
            + point * (expit(value) - y)
            + 0.19 * residual / len(y)
        )
        return loss, z.T @ grad + penalty * beta

    out = minimize(
        objective,
        np.zeros(z.shape[1]),
        jac=True,
        bounds=bounds,
        method="L-BFGS-B",
        options={"maxiter": 320, "ftol": 2.0e-9, "gtol": 8.0e-6},
    )
    if not out.success:
        raise RuntimeError(out.message)
    sd = float(np.std(z @ out.x))
    if sd <= 0.0:
        raise ValueError("The fitted score has zero variance")
    return RankFit(mean, scale, out.x, best == 0, m0, s0, sd)
