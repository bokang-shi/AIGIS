"""Profile-size-tilted training and exact expected-AP decoding.

In a candidate slate, let Y be its recorded memberships and d=max(1,sum Y).
Weight the training objective by 1/d. If Q is the resulting tilted law, the
original distribution is P(y)=Q(y)d(y)/E_Q[d]. Compute the first and second
expected-AP moments and undo the tilt analytically without quadrature.

The transformation of a fitted distribution is exact. Whether that distribution
approximates the recorded profiles accurately is an empirical question.
"""

from __future__ import annotations

import numpy as np


def inverse_objective(y, states, log_weights, visible, mode, mean_inverse):
    """Matched weighted version of profile_sets.objective, mean over examples."""
    import torch.nn.functional as F

    from .profile_sets import likelihood

    independent, _joint, conditional, logits = likelihood(
        y, states, log_weights, visible
    )
    if mode == "inverse":
        fit = independent
    elif mode == "tilted":
        fit = 0.38 * independent + 0.62 * conditional
    else:
        raise ValueError(mode)
    other = logits.masked_fill(y.bool(), -1.0e4).logsumexp(1, keepdim=True)
    count = y.sum(1).clamp_min(1.0)
    pair = (F.softplus(other - logits + 0.36) * y).sum(-1) / count.pow(0.53)
    return ((0.73 * fit + 0.27 * pair) / (count * mean_inverse)).mean()


def recover(probability, mass, subset=None):
    """Return first moments over K, pair moments on subset, marginals, and E_Q[d].

    probability is B x K x S. mass is B x S. subset, if supplied, is
    B x m, using integer candidate indices local to each input slate.
    """
    p = np.asarray(probability, dtype="d")
    w = np.asarray(mass, dtype="d")
    if p.ndim != 3 or w.shape != p.shape[::2]:
        raise ValueError("Mismatched probabilities and state masses")
    if (
        not np.all((p >= 0.0) & (p <= 1.0))
        or np.any(w < 0.0)
        or not np.allclose(w.sum(1), 1.0)
    ):
        raise ValueError("Invalid probabilities")
    n, k, _s = p.shape
    weighted = w / w.sum(1)[:, None]
    m = (p * weighted[:, None, :]).sum(2)
    empty = ((1.0 - p).prod(1) * weighted).sum(1)
    normalizer = m.sum(1) + empty
    first = m / normalizer[:, None]
    v = weighted / normalizer[:, None]
    membership = (p * (1.0 + p.sum(1, keepdims=True) - p) * v[:, None, :]).sum(2)
    if subset is not None:
        index = np.asarray(subset)
        if (
            index.ndim != 2
            or index.shape[0] != n
            or index.dtype.kind not in "iu"
            or np.any(index < 0)
            or np.any(index >= k)
            or np.any(np.diff(np.sort(index, axis=1), axis=1) == 0)
        ):
            raise ValueError("Use valid, distinct slots for each row")
        p = p[np.arange(n)[:, None], index]
    pairs = (p * v[:, None, :]) @ p.transpose(0, 2, 1)
    diagonal = np.arange(p.shape[1])
    pairs[:, diagonal, diagonal] = 0.0
    return first, pairs, np.clip(membership, 0.0, 1.0), normalizer
