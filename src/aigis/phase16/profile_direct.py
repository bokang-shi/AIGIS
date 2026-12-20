"""Rank ten from a latent target-set distribution after a width correction.

There are no observations about this query's targets. The odds factor is
fixed from reference registries or other, unlabelled structures. For a
given ten, expose exact expected AP order, a fixed-first alternative and
the ranking that maximises expected discoveries at every prefix.
"""

from __future__ import annotations

import numpy as np
from scipy.special import expit

from .profile_prefix import keep_first
from .profile_ranking import optimal_order
from .profile_route import route
from .profile_shift import broad_tilt
from .profile_weighted import weighted_moments


def direct(states, weights, ratio, *, budget=10, threshold=5):
    """Arguments are B x K x S logits, B x S masses and odds multiplier.

    Return integer indices relative to the K candidates. Default 10 of
    64. Use batches of 32 to 64 compounds for a 32-component mixture.
    """
    z = np.asarray(states, dtype="d")
    if z.ndim != 3 or not 1 <= budget <= min(16, z.shape[1]):
        raise ValueError("Supply a slate and a valid positive target budget")
    p = expit(z)
    event, conditional, old = route(p, weights, threshold)
    m, g, _ = broad_tilt(old, event, conditional, ratio)
    indices = np.argsort(-m, axis=1, kind="stable")[:, :budget]
    row = np.arange(len(p))[:, None]
    a, b, check, _ = weighted_moments(p, weights, indices, ratio, threshold)
    if not np.allclose(check, m[row, indices], atol=5.0e-10, rtol=1.0e-8):
        raise ArithmeticError("Inconsistent marginal and count calculations")
    order, ap = optimal_order(a, b)
    if budget > 1:
        held, first = keep_first(a, b)
    else:
        held = order
        first = ap
    return {
        "marginal": indices,
        "expected": indices[row, order],
        "first": indices[row, held],
        "posterior": m,
        "broad": g,
        "ap": ap,
        "first_ap": first,
    }
