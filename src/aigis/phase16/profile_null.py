"""Remove target-specific state effects without changing expected coverage.

Each state has the same weight and expected target count as before. Each
target has the same marginal probability as before. The maximum-entropy
law under these constraints is independent Bernoulli within state, with a
target-specific intercept and one common log-odds shift per state.
"""

from __future__ import annotations

import numpy as np
from scipy.special import expit, logit


def common_shift(states, weights, tolerance=2.0e-8):
    z = np.asarray(states, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if z.ndim != 3 or z.shape[::2] != w.shape or not np.all(np.isfinite(z)):
        raise ValueError("states B x K x S must be finite, weights B x S")
    if np.any(w <= 0.0) or not np.allclose(w.sum(1), 1.0):
        raise ValueError("Each state must have positive normalised weight")
    w = w / w.sum(1)[:, None]
    _n, m, s = z.shape
    p = expit(z)
    size = p.sum(1)
    target = (p * w[:, None, :]).sum(2)
    a = logit(target.clip(1.0e-14, 1.0 - 1.0e-14))
    b = logit((size / m).clip(1.0e-14, 1.0 - 1.0e-14))
    b -= (w * b).sum(1)[:, None]
    eye = np.eye(s)
    # Block Newton solve. Eliminate K diagonal target intercepts, then
    # solve one S x S system per molecule. Fix the redundant common shift.
    for _ in range(50):
        t = a[:, :, None] + b[:, None, :]
        u = expit(t)
        e = (w[:, None, :] * u).sum(2) - target
        f = u.sum(1) - size
        if max(np.max(np.abs(e)), np.max(np.abs(f))) < tolerance:
            return t
        v = u * (1.0 - u)
        vw = v * w[:, None, :]
        diag = np.maximum(1.0e-14, vw.sum(2))
        unit = v.transpose(0, 2, 1) / diag[:, None, :]
        g = f - (unit @ e[:, :, None])[:, :, 0]
        h = (v.sum(1) + 1.0e-13)[:, :, None] * eye - unit @ vw
        step_b = np.linalg.solve(h + w[:, None, :], g[:, :, None])[:, :, 0]
        step_a = (e - (vw @ step_b[:, :, None])[:, :, 0]) / diag
        peak = np.maximum(np.abs(step_a).max(1), np.abs(step_b).max(1))
        eta = np.minimum(1.0, 2.5 / np.maximum(1.0e-12, peak))
        a -= step_a * eta[:, None]
        b -= step_b * eta[:, None]
    raise ArithmeticError("Target and breadth moments did not converge")
