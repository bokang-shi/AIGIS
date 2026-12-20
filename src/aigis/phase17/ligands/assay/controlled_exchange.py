"""Price the possible loss in response utility in an outside nomination.

The caller supplies a primary slate, an outside proposal and optionally an
internal alternative. All three preserve position identity. The trigger
uses only forecasts available before any query labels are known.
"""

from __future__ import annotations

import numpy as np


def changes(slate, proposal, roster, score, utility, *, prefix=5):
    """Return the predicted exchange margin and nonnegative exposure loss.

    The roster starts with the eligible tail positions in their original
    order. The remaining entries are new hypotheses outside the original pool.
    """
    if slate.ndim != 2 or not slate.size or not 0 <= prefix < slate.shape[1]:
        raise ValueError("Supply an ordered shortlist and a valid prefix")
    n, k = slate.shape
    tail = k - prefix
    if (
        slate.shape != proposal.shape
        or roster.shape != score.shape
        or score.shape != utility.shape
    ):
        raise ValueError("Unaligned candidate matrices")
    if roster.ndim != 2 or len(roster) != n or roster.shape[1] <= tail:
        raise ValueError("No outside proposals")
    if any(a.dtype.kind not in "iu" for a in (slate, proposal, roster)):
        raise ValueError("Target keys must be integers")
    if not np.array_equal(
        slate[:, :prefix], proposal[:, :prefix]
    ) or not np.array_equal(slate[:, prefix:], roster[:, :tail]):
        raise ValueError(
            "The roster and proposal must preserve the designated positions"
        )
    if not np.isfinite(score).all() or not np.isfinite(utility).all():
        raise ValueError("Check admission and response estimates")
    if np.any(
        np.diff(np.sort(np.column_stack((slate[:, :prefix], roster)), axis=1), axis=1)
        == 0
    ):
        raise ValueError("Target keys must be unique within a query")
    if np.any(np.diff(np.sort(proposal, axis=1), axis=1) == 0):
        raise ValueError("Duplicate proposed targets")
    use = proposal[:, prefix:] != slate[:, prefix:]
    hit = roster[:, None, tail:] == proposal[:, prefix:, None]
    if not np.array_equal(hit.any(2), use):
        raise ValueError("Replacements must be external")
    index = np.where(use, tail + hit.argmax(2), np.arange(tail))
    benefit = np.take_along_axis(score, index, axis=1) - score[:, :tail]
    if np.any(benefit < 0.0):
        raise ValueError("Every proposed exchange must be competitive")
    loss = utility[:, :tail] - np.take_along_axis(utility, index, axis=1)
    return benefit, np.maximum(loss, 0.0)


def select(internal, proposal, gain, risk, price):
    """Fall back to the within-pool decision when a proposal is vetoed."""
    if (
        internal.ndim != 2
        or internal.shape != proposal.shape
        or gain.shape != risk.shape
        or not gain.size
    ):
        raise ValueError("Expected aligned decisions")
    if (
        len(gain) != len(internal)
        or gain.ndim != 2
        or gain.shape[1] > internal.shape[1]
    ):
        raise ValueError("Check tail width")
    if any(
        not np.isfinite(t).all() or np.any(t < 0.0)
        for t in (gain, risk, np.asarray(price))
    ):
        raise ValueError("Expected nonnegative gains, risks and price")
    n = gain.shape[1]
    chosen = internal.copy()
    chosen[:, -n:] = np.where(gain > price * risk, proposal[:, -n:], internal[:, -n:])
    if np.any(np.diff(np.sort(chosen, axis=1), axis=1) == 0):
        raise ValueError("Internal and external replacements must be disjoint")
    return chosen
