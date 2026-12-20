"""Train a candidate correction around the fixed budget without target IDs.

The learner uses per-compound differences between candidates. Its labels are
reported memberships, not statements that unreported candidates are inactive.
No parameter depends on a particular query or protein identifier.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from .mixed_catalogue import normalize_expert

FEATURES = (
    "historical",
    "committee",
    "early",
    "joint",
    "marginal",
    "donor",
    "joint_relative",
    "marginal_relative",
    "committee_relative",
    "donor_relative",
    "event",
    "event_prior",
    "support",
    "support_boundary",
    "local_dispersion",
    "near_event",
    "support_event",
    "vote_event",
    "early_event",
    "donor_event",
    "vote_support",
    "uncertainty",
    "mass",
)


def columns(admission, display, donor, frequency, p, m, b, g):
    """Inputs are calibrated on the source training subset before transfer.

    All arrays B x K, except b with one broad-profile probability per row.
    Use K=64 nominees and target budget 10. Column zero is the historical
    reliability-adjusted support score. There is no feature for ordering.
    """
    freq = np.asarray(frequency, dtype="d")
    if np.any(freq < 0.0):
        raise ValueError("Expected nonnegative training counts")
    shrink = np.sqrt(np.minimum(1.0, freq / 70.0))
    old = admission + 0.25 * np.where(donor < admission, shrink, 1.0) * (
        donor - admission
    )
    bank = np.stack(
        [
            old,
            admission,
            display,
            normalize_expert(logit(np.clip(p, 1.0e-7, 1.0 - 1.0e-7))),
            normalize_expert(logit(np.clip(m, 1.0e-7, 1.0 - 1.0e-7))),
            donor,
        ],
        axis=-1,
    )
    # Only contrasts within each candidate list are relevant to the model.
    boundary = np.sort(bank, axis=1)[:, -11:-9].mean(1, keepdims=True)
    x = np.clip(bank - boundary, -6.0, 6.0)
    prop = x[..., 0]
    dv = x[..., 3:] - prop[:, :, None]
    vote = 0.5 * (dv[..., 0] + dv[..., 1])
    support = np.log1p(freq) / np.log(1000.0)
    event = 2.0 * g - 1.0
    dense = 2.0 * b[:, None] - 1.0
    more = np.stack(
        [
            dv[..., 0],
            dv[..., 1],
            x[..., 1] - prop,
            dv[..., 2],
            event,
            event * dense,
            support,
            (1.0 - shrink),
            np.ptp(x, axis=2),
            np.sqrt(np.maximum(0.0, g * (1.0 - g))),
            support * event,
            vote * event,
            (x[..., 2] - prop) * dense,
            dv[..., 2] * event,
            vote * (1.0 - shrink),
            np.abs(dv[..., 0] - dv[..., 1]),
            p,
        ],
        axis=2,
    )
    result = np.concatenate([x, more], axis=2)
    assert result.shape[2] == len(FEATURES) and np.isfinite(result).all()
    return result.astype("f")


def contrast(f, y, *, budget=10):
    """Construct positive-minus-unrecorded differences close to the cutoff.

    Use only pairs that straddle the threshold according to at least one
    expert. Ignore ties in membership and equally weight each query.
    """
    n, k, _d = f.shape
    ordering = np.argsort(-f[:, :, :6], axis=1, kind="stable")
    ranks = np.empty_like(ordering)
    i = np.arange(n)[:, None, None]
    ranks[i, ordering, np.arange(6)[None, None, :]] = np.arange(k)[None, :, None]
    x = np.arange(n)[:, None]
    # Union of all top tens with a secondary local challenger band.
    initial = np.argsort(-f[:, :, 0], axis=1, kind="stable")[:, : budget * 2]
    top = (ranks < budget).any(2)
    pool = top.copy()
    pool[x, initial] = True
    diffs = []
    weights = []
    owners = []
    for start in range(0, n, 128):
        sl = slice(start, start + 128)
        keep = pool[sl]
        vote = top[sl]
        labels = y[sl].astype(bool)
        q, a, b = np.nonzero(
            (labels & keep)[:, :, None]
            & ((~labels) & keep)[:, None, :]
            & (vote[:, :, None] | vote[:, None, :])
        )
        crossing = ((ranks[sl][q, a] < budget) != (ranks[sl][q, b] < budget)).any(1)
        q, a, b = q[crossing] + start, a[crossing], b[crossing]
        if not len(q):
            continue
        diffs.append(f[q, a] - f[q, b])
        weights.append(1.0 / np.bincount(q)[q])
        owners.append(q)
    if not diffs:
        raise ValueError("No informative exclusive candidate pairs")
    return np.concatenate(diffs), np.concatenate(weights), np.concatenate(owners)


def fit(x, weight, *, channels=None, ridge=35.0):
    """Penalised Bradley–Terry on same-query pairs. Prior is the old score."""
    if ridge <= 0.0:
        raise ValueError("A positive regulariser is required")
    width = x.shape[1] if channels is None else channels
    d = x[:, :width].astype("d")
    center = np.zeros(width)
    center[0] = 1.0
    if not len(d):
        raise ValueError("Empty training split")

    def objective(t):
        margin = d @ t
        regular = t - center
        loss = weight @ np.logaddexp(0.0, -margin) + 0.5 * ridge * (regular @ regular)
        grad = -(d.T @ (weight * expit(-margin))) + ridge * regular
        return loss, grad

    result = minimize(
        objective,
        center,
        method="L-BFGS-B",
        jac=True,
        options={"ftol": 1.0e-11, "maxiter": 160},
    )
    if not result.success:
        raise ArithmeticError(result.message)
    return np.pad(result.x, (0, x.shape[1] - width))


def propose(ids, previous, counts, admission, display):
    """Keep previously admitted targets that have at most 70 ligands."""
    row = np.arange(len(ids))[:, None]
    hold = (ids[:, :, None] == previous[:, None, :]).any(-1) & (counts[ids] <= 70)
    selected = np.argsort(np.where(hold, -np.inf, -admission), axis=1, kind="stable")[
        :, :10
    ]
    top = selected[row, np.argsort(-display[row, selected], 1, kind="stable")]
    assert np.all(hold[row, top].sum(1) == hold.sum(1))
    return ids[row, top]
