"""A single-query selectivity readout from historical active and weak evidence.

This module is only the terminal mathematical operation. It takes trained
margins and historical summaries, never a screening outcome. All margins
and log-contrasts use the first target minus the second target.
"""

from __future__ import annotations

import numpy as np


def contrastive_response(
    base,
    switched,
    paired,
    marginal,
    *,
    mixed_log,
    activity_odds,
    local_odds,
    broad_count,
    local_broad,
    mode="balanced",
):
    """Compute a signed selectivity score on scalar or broadcastable arrays.

    base is the prior-corrected selectivity margin. switched is the activity
    response calibrated on the weaker of two opposite historical signs.
    paired and marginal share a historical contrast loss and differ only
    in access to same-pair measurements across endpoints.

    mixed_log is the smaller log(1 + mixed-panel support) of the two targets.
    activity_odds is the contrast of log(1 + active) minus log(1 + weak)
    from historical dose data. local_odds uses chemistry-weighted counts
    divided by that ligand's breadth of testing. broad_count and local_broad
    are contrasts of log(1 + broad count) without and with chemistry
    weighting, respectively. Neither broad
    record counts nor a missing value supply a weak activity label.
    """
    values = [
        base,
        switched,
        paired,
        marginal,
        mixed_log,
        activity_odds,
        local_odds,
        broad_count,
        local_broad,
    ]
    x, s, p, m, n, a, c, b, d = np.broadcast_arrays(
        *[np.asarray(v, dtype=np.float64) for v in values]
    )
    if np.any(n < 0) or not all(
        np.isfinite(v).all() for v in (x, s, p, m, n, a, c, b, d)
    ):
        raise ValueError("Expected finite margins and nonnegative mixed support")
    if mode not in ("balanced", "ordinary"):
        raise ValueError("Expected balanced or ordinary")
    corrected = x + (s + p - m) / 8.0
    sparse = 1.0 / (1.0 + np.exp(np.minimum(n - 2.0, 700.0)))
    odds_update = 0.5 * sparse * np.tanh((a - c) / 4.0)
    if mode == "ordinary":
        return corrected + odds_update
    conflict = 1.0 / (1.0 + np.exp(1.8 * (1.0 - np.abs(b - a))))
    broad_update = 0.25 * np.tanh((d - b) / 4.0)
    return corrected + conflict * broad_update + (1.0 - conflict) * odds_update
