"""A restrained uplift of a full ranking by empirical evidence differences.

Use the same compound, target and historical records on both sides.
The input is a log probability difference between a model with true
links and a comparison network. A missing comparison has no effect.
This operator never estimates a multiplier from evaluation outcomes.
"""

from __future__ import annotations

import numpy as np
from scipy.special import log_expit


def uplift(logit, reference):
    x = np.asarray(logit)
    z = np.asarray(reference)
    if x.shape != z.shape or not np.isfinite(x).all() or not np.isfinite(z).all():
        raise ValueError("Matched finite logits required.")
    return log_expit(x) - log_expit(z)


def correction(raw, ids, value, usable, *, k=10):
    """Centre each query, then allow half a typical adjacent score gap.

    For each lane (membership, rank), use its own median spacing among
    the original top k members. Raw model scores can be on different
    scales. The bounded intervention is equivariant to affine scaling of
    each lane with a strictly positive factor.
    """
    x = np.asarray(raw)
    ids = np.asarray(ids)
    v = np.asarray(value, dtype="d")
    ok = np.asarray(usable, bool) & (ids >= 0)
    if (
        x.shape != (*ids.shape, 2)
        or v.shape != ids.shape
        or ok.shape != ids.shape
        or k < 2
    ):
        raise ValueError("Invalid score or matching axes.")
    if not np.isfinite(x[ids >= 0]).all() or not np.isfinite(v[ok]).all():
        raise ValueError("Non-finite supplied scores.")
    if np.any((ids >= 0).sum(1) < k):
        raise ValueError("Too few upstream candidates.")
    order = np.argsort(-np.where(ids >= 0, x[:, :, 0], -np.inf), axis=1, kind="stable")[
        :, :k
    ]
    scores = np.take_along_axis(x, order[:, :, None], axis=1)
    gaps = np.diff(np.sort(scores, axis=1), axis=1)
    cap = 0.5 * np.median(gaps, axis=1)
    # Median of valid scores only, with an all-unavailable row neutral.
    count = ok.sum(1)
    sorted_v = np.sort(np.where(ok, v, np.inf), axis=1)
    row = np.arange(len(v))
    lo = sorted_v[row, np.maximum(0, (count - 1) // 2)]
    hi = sorted_v[row, count // 2]
    centre = np.where(count > 0, 0.5 * (lo + hi), 0.0)
    change = np.where(ok, np.tanh((v - centre[:, None]) / np.log(2.0)), 0.0)
    return (cap[:, None, :] * change[:, :, None]).astype(x.dtype)
