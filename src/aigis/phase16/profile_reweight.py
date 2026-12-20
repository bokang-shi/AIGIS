"""Convex source fitting of a set-level evidence correction.

The common score adjustment is f_i @ beta for target i, with no learned
target identifier. A full update also adds each state's log normaliser
to its log mixture weight. A frozen-state control changes the logits
alone. A one-state control first collapses to independent marginals.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, logit, logsumexp, softmax

from .profile_update import _log, _validate

CONDITIONS = ("independent", "fixed", "joint")


def calibration(scores, labels):
    """Fit the same regularised calibration even at a stalled line search."""
    from scipy.optimize import brentq

    from .profile_prevalence import Calibration, _logit, fitted_calibration

    try:
        return fitted_calibration(scores, labels)
    except ArithmeticError:
        pass
    x = _logit(scores)
    y = np.asarray(labels, "d")
    n = len(y)

    def intercept(beta):
        return brentq(lambda a: (expit(a + x * beta) - y).sum() + a, -n - 1.0, n + 1.0)

    def slope(beta):
        return (expit(intercept(beta) + x * beta) - y) @ x + beta - 1.0

    b = 0.0 if slope(0.0) >= 0.0 else brentq(slope, 0.0, 2.0 + np.abs(x).sum())
    a = intercept(b)
    check = expit(a + b * x) - y
    if (
        abs(check.sum() + a) > 1.0e-6
        or abs(min(check @ x + b - 1.0, 0.0) if b == 0.0 else check @ x + b - 1.0)
        > 1.0e-6
    ):
        raise ArithmeticError("Constrained calibration did not converge")
    return Calibration(float(y.mean()), float(a), float(b))


def _law(states, weight, condition):
    if condition not in CONDITIONS:
        raise ValueError("Unknown update condition")
    if condition != "independent":
        return states, weight
    mean = (expit(states) * weight[:, None, :]).sum(2)
    return logit(mean.clip(1.0e-12, 1.0 - 1.0e-12))[:, :, None], np.ones(
        (len(states), 1)
    )


def _design(feature, center, scale):
    f = np.asarray(feature, dtype="d")
    if f.ndim != 3 or f.shape[-1] != len(center) or not np.isfinite(f).all():
        raise ValueError("Expected finite, aligned candidate features")
    x = ((f - center) / scale).clip(-5.0, 5.0)
    return np.concatenate([np.ones((*x.shape[:2], 1)), x], axis=2)


@dataclass
class Adjustment:
    condition: str
    center: list
    scale: list
    coefficient: list
    ridge: float

    def posterior(self, states, weight, feature):
        x = _design(feature, np.array(self.center), np.array(self.scale))
        delta = x @ np.array(self.coefficient)
        z, w, d = _validate(states, weight, delta)
        z, w = _law(z, w, self.condition)
        u = z + d[:, :, None]
        if self.condition == "fixed" or z.shape[2] == 1:
            return u, w
        change = (np.logaddexp(0.0, u) - np.logaddexp(0.0, z)).sum(1)
        return u, softmax(_log(w) + change, axis=1)


def objective(
    feature, states, weight, truth, coefficient, condition, ridge, *, curvature=True
):
    """Evaluate NLL relative to zero update, score and exact positive Hessian.

    The Hessian is the expected variance within one latent state plus
    the variance of the state-specific expected feature totals. For the
    frozen state control, use a mean of component log normalisers. This
    gives a convex surrogate with no between-state curvature.
    """
    n = len(states)
    d = len(coefficient)
    value = 0.0
    gradient = np.zeros(d)
    hessian = np.zeros((d, d))
    for start in range(0, n, 512):
        sl = slice(start, start + 512)
        x, y = feature[sl], truth[sl]
        z, w = states[sl], weight[sl]
        gap = x @ coefficient
        u = z + gap[:, :, None]
        change = (np.logaddexp(0.0, u) - np.logaddexp(0.0, z)).sum(1)
        if condition == "fixed":
            pi = w
            value += float((change * w).sum())
        else:
            lw = _log(w) + change
            pi = softmax(lw, axis=1)
            value += float(logsumexp(lw, axis=1).sum())
        value -= float((gap * y).sum())
        probability = expit(u)
        mean = (probability * pi[:, None, :]).sum(2)
        gradient += np.einsum("nkd,nk->d", x, mean - y)
        if not curvature:
            continue
        var = (probability * (1.0 - probability) * pi[:, None, :]).sum(2)
        flat = x.reshape(-1, d)
        hessian += flat.T @ (flat * var.reshape(-1, 1))
        if condition != "fixed" and z.shape[2] > 1:
            deviation = np.swapaxes(probability - mean[:, :, None], 1, 2) @ x
            diff = deviation.reshape(-1, d)
            hessian += diff.T @ (diff * pi.reshape(-1, 1))
    value = value / n + 0.5 * ridge * float(coefficient @ coefficient)
    gradient = gradient / n + ridge * coefficient
    hessian = hessian / n + np.eye(d) * ridge
    return value, gradient, hessian


def fit(feature, states, weight, truth, condition, *, ridge=0.015, steps=18):
    """Fit on source-only out-of-fold predictions with damped Newton steps."""
    z, w, y = _validate(states, weight, truth)
    if not ((y == 1) | (y == 0)).all() or not len(z) or ridge <= 0 or steps < 1:
        raise ValueError(
            "Require a nonempty binary source and positive regularisation."
        )
    f = np.asarray(feature, dtype="d")
    if f.ndim != 3 or f.shape[:2] != y.shape:
        raise ValueError("Feature dimensions disagree")
    center = f.mean((0, 1))
    scale = f.std((0, 1)).clip(min=0.15)
    x = _design(f, center, scale)
    z, w = _law(z, w, condition)
    prior = np.zeros(x.shape[2])
    history = []

    def evaluate(t, **kw):
        return objective(x, z, w, y, t, condition, ridge, **kw)

    for _ in range(steps):
        cost, g, h = evaluate(prior)
        history.append([float(cost), float(np.max(np.abs(g)))])
        if history[-1][1] < 1.0e-7:
            break
        direction = np.linalg.solve(h, g)
        length = 1.0
        slope = g @ direction
        while length >= 1.0e-7:
            trial = prior - length * direction
            new = evaluate(trial, curvature=False)[0]
            if new <= cost - length * 1.0e-4 * slope:
                prior = trial
                break
            length *= 0.5
        if length < 1.0e-7:
            break
    return Adjustment(
        condition, center.tolist(), scale.tolist(), prior.tolist(), ridge
    ), history
