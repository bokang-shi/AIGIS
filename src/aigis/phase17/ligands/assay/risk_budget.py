"""Separate missing assays and inconclusive measurements from excess weak risk.

The caller supplies aligned held-group estimates. Historical measurement
opportunity alone may reflect selection rather than response. One comparison
uses P(active | decisive, support), the other the corresponding probability
conditioned on directional chemical evidence as well. This standardisation
is predictive. It does not identify the causal effect of running a new assay.
"""

from __future__ import annotations

import numpy as np


def expected_evidence(measured, resolved, active, baseline, *, power=0.5):
    """Return weak-risk changes and interpretable matched controls.

    power=1 corresponds to expected weak records under a Bernoulli factorisation.
    Lower powers temper the penalty on undersampled hypotheses.
    """
    m, r, a, b = (
        np.asarray(x, dtype=float) for x in (measured, resolved, active, baseline)
    )
    if m.ndim != 2 or not m.size or not 0.0 <= power <= 1.0:
        raise ValueError("Expected query by nominee estimates and exponent in [0,1]")
    for x in (m, r, a, b):
        if (
            x.shape != m.shape
            or not np.isfinite(x).all()
            or np.any((x < 0.0) | (x > 1.0))
        ):
            raise ValueError("Require finite and aligned probabilities")
    w = m**power * r
    gain = w * (a - b)
    return {
        "excess": gain,
        "penalty": np.minimum(gain, 0.0),
        "support": w * (b - 1.0),
        "raw": w * (a - 1.0),
        "uniform": a - b,
        "untempered": m * r * (a - b),
    }


def rerank_pool(priority, display, protect, initial, delta, weight):
    """Select a fixed-size shortlist, preserving first choice and protected IDs.

    The returned positions index the supplied pool. The display score orders
    all positions after the first. Original pool order breaks ties.
    """
    if (
        priority.ndim != 2
        or initial.ndim != 2
        or len(initial) != len(priority)
        or not initial.size
    ):
        raise ValueError("Check candidate dimensions")
    for x in (priority, display, protect, delta):
        if x.shape != priority.shape or not np.isfinite(x).all():
            raise ValueError("Check alignment and missing scores")
    n, k = initial.shape
    if (
        initial.dtype.kind not in "iu"
        or initial.min() < 0
        or initial.max() >= priority.shape[1]
        or np.any(np.diff(np.sort(initial, axis=1), axis=1) == 0)
    ):
        raise ValueError("Use a valid incumbent slate")
    if protect.dtype != bool or not np.isfinite(weight) or weight < 0.0:
        raise ValueError("Supply boolean guards and nonnegative strength")
    row = np.arange(n)[:, None]
    if not np.array_equal(protect.sum(1), protect[row, initial].sum(1)):
        raise ValueError("Incumbent omitted a protected target")
    first = initial[:, :1]
    score = np.where(protect, np.inf, priority + weight * delta)
    score[row, first] = np.inf
    chosen = np.argsort(-score, axis=1, kind="stable")[:, :k]
    positions = np.argsort(
        -np.where(chosen == first, np.inf, display[row, chosen]), axis=1, kind="stable"
    )
    return chosen[row, positions]
