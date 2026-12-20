"""Counterfactual molecular evidence for a fixed set of candidate targets.

Given one trained model, run it with both auxiliary views present, with each
view individually masked, and with both masked. The four arrays must align to
the same query and target rows. Calibrate exclusively on out-of-fold scores.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import expit

from .panel17 import centre, ranked


@dataclass(frozen=True)
class CandidateScores:
    """Calibrated incumbent scores and its mandatory low-support members."""

    admission: np.ndarray
    display: np.ndarray
    anchors: np.ndarray

    def __post_init__(self):
        if self.admission.ndim != 2 or not self.admission.size:
            raise ValueError("Use a non-empty candidate matrix")
        if (
            self.admission.shape != self.display.shape
            or self.display.shape != self.anchors.shape
        ):
            raise ValueError("Candidate matrices must align")
        if self.anchors.dtype != np.bool_ or not all(
            np.isfinite(x).all() for x in (self.admission, self.display)
        ):
            raise ValueError("Check the anchor mask and the incumbent scores")

    def order(self, update=0.0, budget=10):
        """Return candidate positions. Gather the corresponding target IDs separately."""
        if not 0 < budget <= self.admission.shape[1]:
            raise ValueError("Invalid target budget")
        if np.any(self.anchors.sum(1) > budget) or not np.isfinite(update).all():
            raise ValueError("Invalid anchors or score adjustment")
        if np.ndim(update) > 0 and np.shape(update) != self.admission.shape:
            raise ValueError("A correction is required for each candidate")
        return ranked(
            self.admission + update, self.display + update, self.anchors, budget
        )

    def full_order(self, budget=10):
        leading = self.order(budget=budget)
        score = np.asarray(self.admission, dtype=np.float64).copy()
        np.put_along_axis(score, leading, np.inf, axis=1)
        tail = np.argsort(-score, axis=1, kind="stable")[:, budget:]
        return np.concatenate((leading, tail), axis=1)


@dataclass(frozen=True)
class Interventions:
    """Logits from the same checkpoint, for the same candidates.

    graph and language each keep their named auxiliary view and mask the other.
    Every forward pass retains the five fingerprint channels.
    """

    both: np.ndarray
    graph: np.ndarray
    language: np.ndarray
    neither: np.ndarray

    def effects(self):
        """Attribute the score shift relative to fingerprints alone.

        Half the non-additive component goes to each auxiliary view. Use these
        quantities to diagnose the model's dependence on its inputs. They do
        not identify physical causes of a measured response.
        """
        x, g, t, f = (
            np.asarray(a, dtype=np.float32)
            for a in (self.both, self.graph, self.language, self.neither)
        )
        if x.ndim != 2 or not all(
            a.shape == x.shape and np.isfinite(a).all() for a in (x, g, t, f)
        ):
            raise ValueError("All interventions must be aligned finite matrices")
        dg = 0.5 * ((g - f) + (x - t))
        dt = 0.5 * ((t - f) + (x - g))
        interaction = (x - g) - (t - f)
        return dg, dt, interaction


def _scaled(x):
    return np.maximum(-12.0, centre(np.asarray(x, dtype=np.float32)))


def _rank(x):
    order = np.argsort(-x, axis=1, kind="stable")
    return np.log1p(np.argsort(order, axis=1).astype(np.float32))


def fields(base, extra, views=(), *, mode="prior", seed=9821):
    """Return features without using observed target identities or outcomes.

    extra is a finite [query, candidate, feature] array shared by all arms.
    Supply one Interventions object per molecular model. The permutation
    control preserves both endpoint logits for every candidate and shuffles
    only the decomposition within its own molecule.
    """
    modes = ("prior", "fingerprint", "full", "paired", "resolved", "permuted")
    if mode not in modes or mode != "prior" and len(views) == 0:
        raise ValueError("Choose a valid mode and supply the requested views")
    if (
        extra.ndim != 3
        or extra.shape[:2] != base.admission.shape
        or not np.isfinite(extra).all()
    ):
        raise ValueError("Check the aligned baseline features")
    x = [
        base.admission,
        base.display,
        base.anchors,
        base.admission - base.display,
        _rank(base.admission),
        _rank(base.display),
    ]
    x.extend(extra.transpose(2, 0, 1))
    if mode != "prior":
        rng = np.random.default_rng(seed)
        for view in views:
            if view.both.shape != base.admission.shape:
                raise ValueError("Inconsistent candidate axis")
            if mode != "fingerprint":
                x.extend((_scaled(view.both), _rank(view.both)))
            if mode != "full":
                x.extend((_scaled(view.neither), _rank(view.neither)))
            if mode in ("paired", "resolved", "permuted"):
                dg, dt, pair = view.effects()

                # Eliminate logit shifts common to all targets of one molecule.
                def relative(a):
                    return a - np.mean(a, axis=1, keepdims=True)

                x.append(relative(dg + dt))
                if mode != "paired":
                    contrast = relative(dg - dt)
                    coupling = relative(pair)
                    if mode == "permuted":
                        order = rng.permuted(
                            np.broadcast_to(
                                np.arange(contrast.shape[1]), contrast.shape
                            ),
                            axis=1,
                        )
                        contrast = np.take_along_axis(contrast, order, axis=1)
                        coupling = np.take_along_axis(coupling, order, axis=1)
                    x.extend((contrast, coupling))
    out = np.stack([np.asarray(z, dtype=np.float32) for z in x], axis=-1)
    if not np.isfinite(out).all():
        raise ValueError("Non-finite features")
    return out


def swap_cost(observed, order, budget=10):
    """Exact AP and hit changes for each active versus unreported swap.

    Compute changes before division by the query's fixed number of relevant
    targets. The subsequent within-query normalisation cancels that common
    denominator even when some true targets are outside the candidate set.

    Returned indices address the flattened input grid, not the ordered rows.
    Swaps entirely outside the budget do not contribute to the objective.
    """
    if (
        observed.ndim != 2
        or observed.shape != order.shape
        or not 0 < budget <= observed.shape[1]
    ):
        raise ValueError("Invalid catalogue or target budget")
    n, k = observed.shape
    if not np.all((observed == 0) | (observed == 1)):
        raise ValueError("Use binary membership records")
    if order.dtype.kind not in "iu" or not np.all(
        np.sort(order, axis=1) == np.arange(k)
    ):
        raise ValueError("Expected a permutation of the candidate positions")
    y = np.take_along_axis(observed, order, axis=1).astype(bool)
    q, i, j = np.nonzero(y[:, :, None] & ~y[:, None, :])
    keep = np.minimum(i, j) < budget
    q, i, j = q[keep], i[keep], j[keep]
    left = np.minimum(i, j)
    right = np.maximum(i, j)
    reciprocal = np.where(np.arange(k) < budget, 1.0 / np.arange(1, k + 1), 0.0)
    before = np.concatenate((np.zeros((n, 1)), np.cumsum(y, axis=1)), axis=1)
    harmonic = np.concatenate(
        (np.zeros((n, 1)), np.cumsum(y * reciprocal, axis=1)), axis=1
    )
    # Earlier placement advances this hit, and bumps the precision at each
    # intervening hit. Everything beyond the second position is unchanged.
    pre = before[q, left] + 1.0
    inside = before[q, right] - before[q, left + 1]
    middle = harmonic[q, right] - harmonic[q, left + 1]
    ap = pre * reciprocal[left] - (pre + inside) * reciprocal[right] + middle
    hits = (right >= budget).astype(np.float64)
    ii = q * k + order[q, i]
    jj = q * k + order[q, j]
    return ii, jj, hits, ap


def swap_mass(hits, ap, positive, k):
    """Give each represented molecule unit mass split between the two criteria."""
    rows = positive // k
    if not len(rows):
        raise ValueError("No record contrasts on this calibration split")

    def normalize(v):
        mass = np.bincount(rows, weights=v)[rows]
        return np.divide(v, mass, out=np.zeros_like(v), where=mass > 0)

    return normalize(normalize(hits) + normalize(ap))


def pair_derivative(logits, positive, other, weights):
    """Gradient and diagonal Hessian of a weighted logistic pair loss."""
    s = np.asarray(logits, dtype=np.float64).ravel()
    residual = expit(s[other] - s[positive])
    g = weights * residual
    h = g * (1.0 - residual)

    def collect(idx, value):
        return np.bincount(idx, value, minlength=len(s))

    return collect(other, g) - collect(positive, g), collect(positive, h) + collect(
        other, h
    )


def fit_correction(base, x, observed, *, budget=10, rounds=72, workers=1):
    """Fit a residual on the incumbent's fixed ordering using calibration rows only."""
    import lightgbm as lgb

    if (
        x.shape[:2] != base.admission.shape
        or x.ndim != 3
        or observed.shape != x.shape[:2]
    ):
        raise ValueError("Training arrays differ")
    if rounds < 1 or workers < 1 or not np.isfinite(x).all():
        raise ValueError("Invalid boosting configuration or features")
    n, k, p = x.shape
    i, j, hits, ap = swap_cost(observed, base.full_order(budget), budget)
    mass = swap_mass(hits, ap, i, k)
    parent = (0.5 * (base.admission + base.display)).ravel()

    def objective(update, _data):
        return pair_derivative(parent + update, i, j, mass)

    training = lgb.Dataset(
        np.ascontiguousarray(x.reshape(n * k, p), dtype=np.float32),
        label=observed.ravel(),
        free_raw_data=True,
    )
    params = {
        "objective": objective,
        "num_leaves": 23,
        "learning_rate": 0.055,
        "max_bin": 71,
        "lambda_l2": 0.7,
        "min_data_in_leaf": 70,
        "min_sum_hessian_in_leaf": 0.03,
        "num_threads": workers,
        "force_col_wise": True,
        "seed": 6719,
        "deterministic": True,
        "verbosity": -1,
        "metric": "None",
    }
    return lgb.train(params, training, num_boost_round=rounds)


def correction(model, x, *, workers=1):
    """Apply the fitted correction in the original query and target order."""
    if x.ndim != 3 or model.num_feature() != x.shape[2] or not np.isfinite(x).all():
        raise ValueError("Check molecular features against fitted model")
    return model.predict(
        x.reshape(-1, x.shape[2]), raw_score=True, num_threads=workers
    ).reshape(x.shape[:2])
