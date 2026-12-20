"""Transfer a fitted profile receiver into a new molecular committee.

Inputs are predictions or reference statistics. There is no argument for a
destination query's activity, assay participation or total number of labels.
"""

from __future__ import annotations

import numpy as np
from scipy.special import expit, logit, softmax

from .profile_exchange import columns, propose
from .profile_predictor import Slate
from .profile_prefix import keep_first
from .profile_ranking import impose_marginals, moments
from .profile_route import route
from .profile_shift import broad_tilt


def logscore(p):
    return logit(np.clip(p, 1.0e-7, 1.0 - 1.0e-7))


def imported(
    slates,
    prior,
    counts,
    donor,
    z,
    log_weights,
    auxiliary,
    ratio,
    coefficients,
    *,
    order=True,
):
    """Score a small batch of structures using a source-trained receiver.

    slates is a Slate of B x 64 unique proposals with normalised base
    admission and display scores. prior contains ten distinct earlier
    choices from those proposals. counts is the vector of nonnegative
    ligand support in the destination reference. donor is its normalised
    B x 64 donor consensus. z is B x 64 x S logits, log_weights is B x S.
    auxiliary contains B x 64 probabilities from the matched marginal fit.
    ratio is the broad-profile odds multiplier based on training data.
    coefficients holds 6 parameters fitted to pair differences on the source.
    """
    if not isinstance(slates, Slate):
        raise TypeError("Expect a Slate")
    ids = slates.ids
    n = len(ids)
    if ids.shape != (n, 64) or prior.shape != (n, 10) or z.shape[:2] != (n, 64):
        raise ValueError("Expect 64 candidates and ten previous targets")
    if any(
        x.shape != ids.shape
        for x in (auxiliary, donor, slates.display, slates.admission)
    ):
        raise ValueError("Unequal proposal shapes")
    if np.any(ids < 0) or np.any(ids >= len(counts)) or np.any(counts[ids] < 0):
        raise ValueError("Invalid target ID or support")
    if np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0) or np.any(
        np.diff(np.sort(prior, axis=1), axis=1) == 0
    ):
        raise ValueError("Duplicate nominees")
    if not (ids[:, :, None] == prior[:, None, :]).any(axis=1).all():
        raise ValueError("Previous ten are outside the slate")
    coefficients = np.asarray(coefficients, dtype="d")
    if coefficients.shape != (6,) or not np.isfinite(coefficients).all():
        raise ValueError("Expect six finite contrast coefficients")
    if np.any(auxiliary < 0.0) or np.any(auxiliary > 1.0):
        raise ValueError("Invalid auxiliary probabilities")
    mass = softmax(log_weights.astype("d"), axis=1)
    b, t, p = route(expit(z.astype("d")), mass, 5)
    shifted, part, gate = broad_tilt(p, b, t, ratio)
    alternate = expit(logscore(auxiliary.astype("d")) + logscore(shifted) - logscore(p))
    x = columns(
        slates.admission,
        slates.display,
        donor,
        counts[ids],
        shifted,
        alternate,
        part,
        gate,
    )
    correction = x[:, :, :6] @ coefficients
    historic = 0.75 * slates.display + 0.25 * donor
    chosen = propose(ids, prior, counts, correction, historic)
    out = {
        "order": chosen,
        "prior_display": chosen,
        "membership": correction,
        "conditional_breadth": gate,
        "expected_width": shifted.sum(1),
    }
    if not order:
        return out
    # The base order supplies the level and spread of scores on the slate.
    # Use the source dependence without applying the breadth shift twice.
    row = np.arange(n)[:, None]
    perm = np.argsort(-historic, 1, kind="stable")
    raw = np.empty_like(p)
    raw[row, perm] = np.sort(logscore(p), axis=1)[:, ::-1]
    calibrated = impose_marginals(z, mass, expit(raw))
    ix = (chosen[:, :, None] == ids[:, None, :]).argmax(-1)
    a, c = moments(calibrated, mass, ix)
    rank, value = keep_first(a[row, ix], c)
    out.update(order=chosen[row, rank], expected_ap=value)
    return out
