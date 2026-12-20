"""Price a single response-motivated replacement against expected retrieval.

Only one position may change. This allows the expected AP change for every
possible substitute to be evaluated exactly under a working independent
Bernoulli model for the supplied pool. AP is normalised by all positives
in that pool. Neither a realised count nor reference labels are required.
"""

from __future__ import annotations

import numpy as np
from scipy.special import expit, logit


def _verify(p, order):
    if (
        p.ndim != 2
        or order.ndim != 2
        or len(order) != len(p)
        or not order.size
        or order.dtype.kind not in "iu"
    ):
        raise ValueError("Expected aligned probabilities and ordered integer positions")
    if np.any((p < 0) | (p > 1)) or not np.isfinite(p).all():
        raise ValueError("Invalid nominee probabilities")
    if (
        order.min() < 0
        or order.max() >= p.shape[1]
        or np.any(np.diff(np.sort(order, axis=1), axis=1) == 0)
    ):
        raise ValueError("Use distinct and valid selected positions")


def align_pool(probability, rank_score, *, width=14):
    """Match the total predicted count using a target-independent intercept."""
    p = np.asarray(probability, dtype="d")
    z = np.asarray(rank_score, dtype="d")
    if p.shape != z.shape or p.ndim != 2 or not p.size or width < 1:
        raise ValueError("Expected a rank score for every probability")
    if (
        not np.isfinite(z).all()
        or not np.isfinite(p).all()
        or np.any((p < 0) | (p > 1))
    ):
        raise ValueError("Invalid projection inputs")
    spread = np.sort(logit(p.clip(1.0e-7, 1.0 - 1.0e-7)), 1)[:, -width:].std(
        1, keepdims=True
    )
    z = z * np.maximum(0.125, spread)
    goal = p.sum(1, keepdims=True)
    low = -40.0 - z.max(1, keepdims=True)
    high = 40.0 - z.min(1, keepdims=True)
    for _ in range(46):
        middle = (high + low) * 0.5
        more = expit(z + middle).sum(1, keepdims=True) < goal
        low = np.where(more, middle, low)
        high = np.where(more, high, middle)
    result = expit(z + 0.5 * (low + high))
    if np.max(np.abs(result.sum(1, keepdims=True) - goal)) > 1.0e-7:
        raise ArithmeticError("Projection failed")
    return result


def ap_change(probability, order):
    """Return predicted change in AP and count for each rank and candidate.

    An illegal duplicate substitution has no interpretation. Such positions
    must be disabled by the downstream selector. Inputs should be batched.
    """
    p = np.asarray(probability, dtype="d")
    _verify(p, order)
    n, k = order.shape
    x, w = np.polynomial.legendre.leggauss((p.shape[1] + 1) // 2)
    x = (x + 1.0) / 2.0
    w = w / 2.0
    table = 1.0 + (x[None, :, None] - 1.0) * p[:, None, :]
    mass = table.prod(2) * w[None, :]
    density = p[:, None, :] / table
    first = (mass[:, None, :] @ density)[:, 0]
    row = np.arange(n)[:, None]
    incumbent = p[row, order]
    fixed = incumbent[:, None, :] / (
        1.0 + (x[None, :, None] - 1.0) * incumbent[:, None, :]
    )
    # second_moment[n,i,j] is E[Y_i Y_j/N], for i in the shortlist, j
    # in the full pool and i != j. The diagonal has zero coefficient.
    second = (fixed * mass[:, :, None] * x[None, :, None]).transpose(0, 2, 1) @ density
    ranks = np.arange(1, k + 1)
    scale = 1.0 / np.maximum(ranks[:, None], ranks[None, :])
    np.fill_diagonal(scale, 0.0)
    contribution = first[:, None, :] / ranks[None, :, None] + scale @ second
    prior = contribution[row, np.arange(k), order]
    return contribution - prior[:, :, None], p[:, None, :] - incumbent[:, :, None]


def proposal(order, protect, active, weak, penalty, *, preserve=5, pareto=True):
    """Compute response gain and eligible replacements.

    Active and weak are separate query-normalised candidate utilities. The
    strict rule requires a forecast reduction in weak exposure without a
    predicted loss in active retention. The first preserve slots are fixed.
    """
    _verify(active, order)
    _verify(weak, order)
    n, k = order.shape
    if (
        protect.dtype != bool
        or protect.shape != active.shape
        or weak.shape != active.shape
        or not 0 <= preserve <= k
    ):
        raise ValueError("Misaligned evidence or protected slots")
    if not np.isfinite(penalty).all() or np.any(np.asarray(penalty) < 0):
        raise ValueError("Invalid weak cost")
    row = np.arange(n)[:, None]
    allowed = ~protect[row, order]
    allowed[:, :preserve] = False
    vacant = np.ones(active.shape, bool)
    vacant[row, order] = False
    ok = allowed[:, :, None] & vacant[:, None, :]
    a = active[:, None, :] - active[row, order][:, :, None]
    w = weak[:, None, :] - weak[row, order][:, :, None]
    if pareto:
        ok &= (a >= 0.0) & (w < 0.0)
    gain = a - w * np.asarray(penalty).reshape(-1, 1, 1)
    return np.where(ok & (gain > 0.0), gain, 0.0)


def choose(order, gain, cost, intensity):
    """Use at most one exchange per query. A nonpositive gain keeps the slate."""
    if (
        cost.shape != gain.shape
        or cost.shape[:2] != order.shape
        or intensity < 0.0
        or not np.isfinite(intensity)
    ):
        raise ValueError("Bad exchange parameters")
    if np.any(cost < 0.0) or not np.isfinite(gain).all() or not np.isfinite(cost).all():
        raise ValueError("A retrieval cost must be finite and nonnegative")
    utility = intensity * gain - cost
    n, _, m = utility.shape
    i, j = np.divmod(np.argmax(utility.reshape(n, -1), axis=1), m)
    rows = np.flatnonzero(utility[np.arange(n), i, j] > 0.0)
    result = order.copy()
    result[rows, i[rows]] = j[rows]
    return result
