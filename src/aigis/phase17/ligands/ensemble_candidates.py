"""Structure-only molecular candidate lists from censored catalogue logits.

The prediction of a target outside one head's supplied list is censored
at that head's lowest supplied score. This contributes no excess evidence.
No candidate identity is exposed as a covariate.
"""

from __future__ import annotations

import numpy as np


def shortlist(heads, width, columns, *, batch=120):
    """Return a single consensus and order-relative descriptors per nominee."""
    if not heads or width < 2 or columns < width or batch < 1:
        raise ValueError("Check candidate dimensions")
    n = len(heads[0][0])
    h = len(heads)
    if n == 0:
        raise ValueError("No molecules")
    for ids, logits in heads:
        if (
            ids.ndim != 2
            or len(ids) != n
            or ids.shape != logits.shape
            or ids.shape[1] <= width
        ):
            raise ValueError("Each head requires an aligned forecast and lower censor")
        if ids.dtype.kind not in "iu" or ids.min() < 0 or ids.max() >= columns:
            raise ValueError("Check catalogue positions")
        if not np.isfinite(logits).all() or np.any(np.diff(logits, axis=1) > 1.0e-5):
            raise ValueError("Provide finite scores in descending order")
    candidates = np.empty((n, width), "i4")
    gap = np.empty((n, width, h), "f")
    level = np.empty_like(gap)
    rank = np.empty_like(gap)
    for lo in range(0, n, batch):
        sl = slice(lo, lo + batch)
        b = len(candidates[sl])
        q = np.arange(b)[:, None]
        posterior = np.zeros((b, columns), "f")
        for ids, logits in heads:
            key = ids[sl]
            if np.any(np.diff(np.sort(key, axis=1), axis=1) == 0):
                raise ValueError("Repeated head entries")
            z = np.asarray(logits[sl], dtype="f")
            posterior[q, key] += z - z[:, [-1]]
        pool = np.argpartition(-posterior, width - 1, axis=1)[:, :width]
        pool.sort(1)
        # Include every exact tie before the cutoff, then break by catalogue ID.
        cutoff = np.min(posterior[q, pool], axis=1)
        if np.any(cutoff <= 0.0):
            raise ValueError("Insufficient uncensored evidence")
        ambiguous = np.flatnonzero((posterior >= cutoff[:, None]).sum(1) > width)
        if len(ambiguous):
            pool[ambiguous] = np.argsort(-posterior[ambiguous], kind="stable", axis=1)[
                :, :width
            ]
        choice = pool[q, np.argsort(-posterior[q, pool], kind="stable", axis=1)]
        candidates[sl] = choice
        lookup = np.empty_like(posterior, dtype="i4")
        for a, (ids, logits) in enumerate(heads):
            z = np.asarray(logits[sl], dtype="f")
            lookup.fill(z.shape[1])
            lookup[q, ids[sl]] = np.arange(z.shape[1])
            pos = lookup[q, choice]
            val = z[q, np.minimum(pos, z.shape[1] - 1)] - z[:, [0]]
            gap[sl, :, a] = val
            level[sl, :, a] = val / np.maximum(z[:, :14].std(1, keepdims=True), 0.125)
            rank[sl, :, a] = np.log1p(pos)
    out = {}
    for name, values in (("gap", gap), ("relative", level), ("log_rank", rank)):
        for j in range(h):
            out[f"{name}_{j}"] = values[:, :, j]
        out[name + "_mean"] = values.mean(2)
        out[name + "_max"] = values.max(2)
        out[name + "_min"] = values.min(2)
        out[name + "_std"] = values.std(2)
    for depth in (1, 5, 10, 32):
        out["voting_" + str(depth)] = (rank < np.log(depth + 0.25)).mean(2).astype("f")
    return candidates, out


def pooled(fields, utility, *, mix=0.5):
    """Anchor a learned score to the transfer-independent molecular consensus."""
    if not 0 <= mix <= 1:
        raise ValueError("Invalid weight")

    def standard(v):
        spread = np.sort(v, axis=1)[:, -14:].std(1, keepdims=True)
        return (v - v.max(1, keepdims=True)) / np.maximum(0.125, spread)

    return mix * standard(np.asarray(utility)) + (1.0 - mix) * standard(
        fields["gap_mean"]
    )
