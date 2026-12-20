"""Update an entire predicted target set using additional molecular evidence.

Given an original mixture p(y), the adapted law is proportional to
p(y) exp(strength * sum_i y_i * delta_i). This is exponential tilting.
It is exact for the supplied factors. It need not coincide with the
data-generating posterior, especially when the extra score reuses evidence.
A single bounded coefficient can be fitted by convex likelihood on source
OOF labels. Neither training nor inference requires identifying the states.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logsumexp, softmax


def log_factors(more, base, limit=6.0):
    """Input log odds from matched predictors, with and without the feature."""
    more = np.asarray(more, "d")
    base = np.asarray(base, "d")
    if (
        more.ndim != 2
        or more.shape != base.shape
        or not np.isfinite(limit)
        or limit <= 0.0
    ):
        raise ValueError(
            "Require two like-shaped log-odds matrices and a positive cap."
        )
    if not np.isfinite(base).all() or not np.isfinite(more).all():
        raise ValueError("Nonfinite log odds.")
    return np.clip(more - base, -limit, limit)


def _validate(states, weight, delta):
    z = np.asarray(states, "d")
    w = np.asarray(weight, "d")
    d = np.asarray(delta, "d")
    if z.ndim != 3 or w.shape != (z.shape[0], z.shape[2]) or d.shape != z.shape[:2]:
        raise ValueError(
            "Expected N x K x M logits, N x M mixture masses, N x K factors."
        )
    if (
        not all(np.isfinite(v).all() for v in (z, w, d))
        or (w < 0).any()
        or not np.allclose(w.sum(1), 1.0)
    ):
        raise ValueError("Nonfinite values or invalid mixture probabilities.")
    return z, w, d


def _log(w):
    return np.log(w, out=np.full_like(w, -np.inf), where=w > 0.0)


def _propagate(z, w, d, a):
    new = z + float(a) * d[:, :, None]
    ratio = (np.logaddexp(0.0, new) - np.logaddexp(0.0, z)).sum(1)
    return new, _log(w) + ratio


def update(states, weight, delta, strength):
    """Return updated component logits and probabilities, preserving axis order."""
    if not np.isscalar(strength) or not 0.0 <= strength <= 1.0:
        raise ValueError("Use a scalar evidence strength between zero and one.")
    z, w, d = _validate(states, weight, delta)
    u, l = _propagate(z, w, d, strength)
    return u, softmax(l, axis=1)


def statistics(states, weight, delta, truth, strength):
    """Mean change in NLL and exact first and second derivatives."""
    z, w, d = _validate(states, weight, delta)
    y = np.asarray(truth, "d")
    if y.shape != d.shape or not ((y == 1) | (y == 0)).all():
        raise ValueError("Binary source memberships required.")
    u, l = _propagate(z, w, d, strength)
    mass = softmax(l, axis=1)
    p = expit(u)
    a = (p * d[:, :, None]).sum(1)
    mean = (a * mass).sum(1)
    target = (d * y).sum(1)
    within = (p * (1.0 - p) * d[:, :, None] ** 2).sum(1)
    variance = ((within + (a - mean[:, None]) ** 2) * mass).sum(1)
    loss = logsumexp(l, axis=1) - float(strength) * target
    return float(loss.mean()), float((mean - target).mean()), float(variance.mean())


def strength(states, weight, delta, truth):
    """Learn one coefficient on development folds only."""
    z, w, d = _validate(states, weight, delta)
    y = np.asarray(truth, "d")
    if y.shape != d.shape or not ((y == 1) | (y == 0)).all():
        raise ValueError("Binary source memberships required.")
    target = (d * y).sum(1).mean()
    origin = np.logaddexp(0.0, z).sum(1)
    logw = _log(w)

    def gradient(t):
        new = z + t * d[:, :, None]
        posterior = softmax(logw + np.logaddexp(0.0, new).sum(1) - origin, axis=1)
        mean = (expit(new) * d[:, :, None]).sum(1)
        return float((posterior * mean).sum(1).mean() - target)

    if gradient(0.0) >= 0.0:
        return 0.0
    if gradient(1.0) <= 0.0:
        return 1.0
    return float(brentq(gradient, 0.0, 1.0, xtol=1.0e-9))
