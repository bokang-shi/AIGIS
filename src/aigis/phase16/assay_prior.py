"""Prior correction for relative response. Inputs are historical counts only."""

from __future__ import annotations

import numpy as np


def offset(positive, weak, broad, mixed, strength=24.0):
    """Return a bounded left-minus-right margin, positive favouring the left.

    All four arrays have final axis [left protein, right protein]. Positive
    and weak are counts in the same historical endpoint. Broad is the number
    of general positive reports. Mixed counts sum the contributions of
    historical compounds with both measured actives and measured weak
    targets. Give a unit mass to each side of that compound's measurements,
    split equally among the targets on the corresponding side. Sum the two
    masses per target. This can be fractional.
    """
    if not np.isfinite(strength) or strength <= 0:
        raise ValueError("strength must be positive and finite")
    columns = tuple(
        np.asarray(y, dtype=np.float64) for y in (positive, weak, broad, mixed)
    )
    if (
        not columns[0].ndim
        or columns[0].shape[-1] != 2
        or any(y.shape != columns[0].shape for y in columns)
    ):
        raise ValueError("expected four matched arrays ending in a pair")
    if not all(np.isfinite(y).all() and (y >= 0).all() for y in columns):
        raise ValueError("counts must be finite and nonnegative")
    p, w, b, m = columns
    f = np.log1p(p) - np.log1p(w) - 0.5 * np.log1p(p + w) - np.log1p(b)
    gate = 1.0 / (1.0 + (1.0 + m.min(axis=-1)) * np.exp(-2.0))
    return (4.0 / strength) * gate * np.tanh((f[..., 0] - f[..., 1]) / 4.0)
