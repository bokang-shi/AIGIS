"""Fit a response / observation transfer policy for unseen drug-target pairs.

Inputs are two candidate scores, query attributes and observed training
outcomes. Use training-only scores, or intrinsic functions of an external
donor bank that is disjoint from the evaluation data. No corpus or assay
identity is used to predict a new pair.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def _pairs(index, y, limit=48):
    order = np.argsort(index, kind="stable")
    _, counts = np.unique(index, return_counts=True)
    ii, jj, weight = [], [], []
    rng = np.random.default_rng(985)
    starts = counts.cumsum() - counts
    positives = np.add.reduceat(y[order], starts)
    for k in np.flatnonzero((positives > 0) & (positives < counts)):
        rows = order[starts[k] : starts[k] + counts[k]]
        pos, neg = rows[y[rows] == 1], rows[y[rows] == 0]
        n = len(pos) * len(neg)
        j = np.arange(n) if n <= limit else rng.choice(n, limit, replace=False)
        ii.append(pos[j // len(neg)])
        jj.append(neg[j % len(neg)])
        weight.append(np.full(len(j), 1.0 / len(j)))
    if not ii:
        return None
    return np.concatenate(ii), np.concatenate(jj), np.concatenate(weight) / len(ii)


def _matrix(experts, features):
    scores, x = np.asarray(experts, float), np.asarray(features, float)
    if scores.ndim != 2 or scores.shape[1] != 2 or x.ndim != 2 or len(x) != len(scores):
        raise ValueError("Expected rows of two expert scores and aligned features.")
    if not (np.isfinite(scores).all() and np.isfinite(x).all()):
        raise ValueError("Scores and features must be finite.")
    return scores, x


def _gate(parameters, scores, x, reliability):
    units = 1 + int(reliability)
    n = x.shape[1] + 1
    w = parameters.reshape(units, n)
    probability = expit(x @ w[0, 1:] + w[0, 0])
    difference = scores[:, 0] - scores[:, 1]
    mean = scores[:, 1] + probability * difference
    amplitude = 1.0
    if reliability:
        amplitude = 2 * expit(x @ w[1, 1:] + w[1, 0])
    margin = mean * amplitude
    d1 = probability * (1 - probability) * difference * amplitude
    d2 = margin * (1 - amplitude / 2) if reliability else None
    return margin, probability, d1, d2


@dataclass
class Bridge:
    score_mean: np.ndarray
    score_sd: np.ndarray
    feature_mean: np.ndarray
    feature_sd: np.ndarray
    coefficients: np.ndarray
    reliability: bool
    margin_mean: float
    margin_sd: float

    def predict(self, experts, features):
        """Return a standardised correction and the per-pair response weight."""
        scores, x = _matrix(experts, features)
        if x.shape[1] != len(self.feature_mean):
            raise ValueError("Use the same feature order as for fitting.")
        scores = np.clip((scores - self.score_mean) / self.score_sd, -5.0, 5.0)
        x = np.clip((x - self.feature_mean) / self.feature_sd, -4.0, 4.0)
        s, w, _, _ = _gate(self.coefficients, scores, x, self.reliability)
        return (s - self.margin_mean) / self.margin_sd, w


def train_bridge(
    experts,
    features,
    outcome,
    compound,
    receptor,
    *,
    regularization=0.015,
    ranking=(0.20, 0.15),
    reliability=False,
    gain=0.55,
    known_weight=None,
    response_role=None,
    role_weight=0.0,
    training_offset=None,
):
    """Minimise Bernoulli and within-compound/within-receptor ranking losses.

    The first expert predicts conditional activity. The second describes
    whether a chemical neighbourhood tends to be observed at related proteins.
    Feature columns can depend on the query and candidate. Compound and
    receptor IDs are used only to form matched training comparisons. With
    zero feature columns the model learns a constant response weight.
    A training programme with measured weak outcomes may additionally
    supervise routing through response_role=1. A positive/unreported
    collection uses response_role=0. This auxiliary endpoint is never an
    input at prediction time. With role_weight=0 it is unused.
    """
    experts, features = _matrix(experts, features)
    y = np.asarray(outcome, float)
    if y.shape != (len(experts),) or set(y) != {0.0, 1.0}:
        raise ValueError("Expected at least one positive and one negative observation.")
    if len(compound) != len(y) or len(receptor) != len(y):
        raise ValueError("Training groups are not aligned.")
    if (
        regularization <= 0
        or gain <= 0
        or len(ranking) != 2
        or min(ranking) < 0
        or sum(ranking) > 1
    ):
        raise ValueError("Bad regularisation, link scale or rank-loss weights.")
    if known_weight is not None and not 0 <= known_weight <= 1:
        raise ValueError("Fixed weight must be in [0,1].")
    if role_weight < 0:
        raise ValueError("Expected a nonnegative role coefficient.")
    if role_weight:
        role = np.asarray(response_role, float)
        if role.shape != y.shape or set(role) != {0.0, 1.0}:
            raise ValueError(
                "Include both measured and unreported reference programmes."
            )
        mass = role * 0.5 / role.sum() + (1 - role) * 0.5 / (len(role) - role.sum())
    sm, ss = experts.mean(0), experts.std(0).clip(1.0e-8)
    fm, fs = features.mean(0), features.std(0).clip(1.0e-8)
    scores = np.ascontiguousarray(np.clip((experts - sm) / ss, -5.0, 5.0))
    x = np.ascontiguousarray(np.clip((features - fm) / fs, -4.0, 4.0))
    n = len(y)
    offset = np.log(y.mean() / (1 - y.mean()))
    if training_offset is not None:
        # A nested, training-only cold prediction is a fixed nuisance
        # term. The bridge then estimates which evidence adds information.
        extra = np.asarray(training_offset, float)
        if extra.shape != (n,) or not np.isfinite(extra).all():
            raise ValueError("Expected one finite cross-fitted offset per row.")
        offset = offset + extra
    groups = []
    for idx, weight in zip((compound, receptor), ranking):
        if weight:
            g = _pairs(np.asarray(idx), y)
            if g is not None:
                groups.append((weight, g))
    left = 1.0 - sum(weight for weight, _ in groups)
    penalty = np.full((1 + int(reliability), x.shape[1] + 1), regularization)
    penalty[0, 0] *= 0.12
    penalty = penalty.ravel()

    def loss(theta):
        s, _, first, second = _gate(theta, scores, x, reliability)
        a = gain * s + offset
        value = left * np.mean(np.logaddexp(0, a) - y * a)
        grad = left * (expit(a) - y) / n
        for weight, (i, j, w) in groups:
            diff = a[j] - a[i]
            value += weight * (w @ np.logaddexp(0, diff))
            v = weight * w * expit(diff)
            grad += np.bincount(j, weights=v, minlength=n) - np.bincount(
                i, weights=v, minlength=n
            )

        def block(d):
            g = gain * grad * d
            return np.r_[g.sum(), g @ x]

        jacobian = block(first)
        if reliability:
            jacobian = np.concatenate([jacobian, block(second)])
        if role_weight:
            k = 1 + x.shape[1]
            u = x @ theta[1:k] + theta[0]
            value += role_weight * (mass @ (np.logaddexp(0.0, u) - u * role))
            delta = role_weight * mass * (expit(u) - role)
            jacobian[:k] += np.r_[delta.sum(), delta @ x]
        return value + 0.5 * ((penalty * theta) @ theta), jacobian + penalty * theta

    theta = np.zeros(len(penalty))
    if known_weight is not None:
        w = np.clip(known_weight, 1.0e-12, 1.0 - 1.0e-12)
        theta[0] = np.log(w / (1 - w))
    else:
        fit = minimize(
            loss,
            theta,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 90, "ftol": 2.0e-9, "gtol": 3.0e-6},
        )
        if not fit.success:
            raise RuntimeError(fit.message)
        theta = fit.x
    margin, _, _, _ = _gate(theta, scores, x, reliability)
    return Bridge(
        sm,
        ss,
        fm,
        fs,
        theta,
        reliability,
        float(margin.mean()),
        max(0.12, float(margin.std())),
    )
