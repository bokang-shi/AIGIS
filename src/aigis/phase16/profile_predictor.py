"""Prediction from the two molecular profile networks and an earlier committee.

Inputs are private fitted outputs supplied by a caller. The module never
loads labels, models or datasets. Train one marginal and one conditional
ProfileMixture on the same reference data, then pass both predictions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, softmax

from .mixed_catalogue import normalize_expert
from .profile_ranking import impose_marginals, moments, optimal_order
from .profile_route import route


@dataclass(frozen=True)
class Slate:
    """B x 64 unique target IDs, normalised admission and ordering scores."""

    ids: np.ndarray
    admission: np.ndarray
    display: np.ndarray


@dataclass(frozen=True)
class Pair:
    """Two B x 64 logit predictions aligned to one candidate slate.

    conditional contains the state's marginalised membership logits,
    not the B x 64 x 8 logit tensor itself.
    """

    conditional: np.ndarray
    marginal: np.ndarray

    def vote(self):
        return 0.5 * (
            normalize_expert(self.conditional) + normalize_expert(self.marginal)
        )


@dataclass(frozen=True)
class Residual:
    """Optional transfer through the original, unaugmented target proposals."""

    original: Slate
    prediction: Pair


def _index(destination, source):
    hit = destination[:, :, None] == source[:, None, :]
    return np.where(hit.any(2), hit.argmax(2), -1)


def _assign(priority, logits):
    rank = np.argsort(-priority, axis=1, kind="stable")
    aligned = np.empty(rank.shape, "d")
    aligned[np.arange(len(rank))[:, None], rank] = np.sort(logits.astype("d"))[:, ::-1]
    return expit(aligned.clip(-20.0, 20.0))


def _check(ids, shape):
    if (
        ids.shape != shape
        or ids.dtype.kind not in "iu"
        or np.any(ids < 0)
        or np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0)
    ):
        raise ValueError("Expected distinct, valid catalogue indices per query")


def rank_profiles(
    slate,
    prior_ten,
    training_counts,
    profile_ids,
    prediction,
    state_logits,
    log_weights,
    *,
    residual=None,
):
    """Return top tens, conditional gates, and uncalibrated diagnostics.

    Use batches of about 32 queries. The profile_ids index the revised 64
    proposals. The input slate is either that same set or a richer committee
    when residual is supplied. The existing top ten must belong to slate.
    Training_counts is a single vector aligned with the catalogue.
    """
    ids, manual, show = slate.ids, slate.admission, slate.display
    n = len(ids)
    row = np.arange(n)[:, None]
    _check(ids, (n, 64))
    _check(profile_ids, (n, 64))
    _check(prior_ten, (n, 10))
    if n < 1 or ids.max() >= len(training_counts) or np.any(training_counts[ids] < 0):
        raise ValueError("Supply aligned nonnegative reference counts")
    if (
        state_logits.shape[:2] != (n, 64)
        or log_weights.shape != state_logits.shape[::2]
    ):
        raise ValueError("Expected logit array B x 64 x S and log state masses B x S")
    if residual is None and not np.array_equal(ids, profile_ids):
        raise ValueError(
            "Extra-evidence slates require the original residual reference"
        )
    mass = softmax(log_weights.astype("d"), axis=1)
    group, target, base = route(expit(state_logits.astype("d")), mass, 5)
    if not np.allclose(base, expit(prediction.conditional), rtol=1.0e-4, atol=1.0e-6):
        raise ValueError("State and target probabilities disagree")
    index = _index(ids, profile_ids)
    seen = index >= 0
    vote = prediction.vote()[row, index]
    high = np.where(seen, 0.5 * (vote + manual), manual)
    high_order = np.where(seen, 0.5 * (vote + show), show)
    if residual is None:
        low = 0.75 * manual + 0.25 * vote
        low_order = 0.75 * show + 0.25 * vote
    else:
        _check(residual.original.ids, (n, 64))
        link = _index(ids, residual.original.ids)
        delta = residual.prediction.vote()

        def lift(reference):
            return 0.25 * np.where(link >= 0, (delta - reference)[row, link], 0.0)

        low = manual + lift(residual.original.admission)
        low_order = show + lift(residual.original.display)
    alpha = np.where(seen, target[row, index], group[:, None])
    admit = (1.0 - alpha) * low + alpha * high
    display = (1.0 - alpha) * low_order + alpha * high_order
    coefficient = np.sqrt(np.minimum(1.0, training_counts[ids].astype("f") / 70.0))
    admit = np.where(admit < manual, manual + coefficient * (admit - manual), admit)
    previous = _index(prior_ten, ids)
    if np.any(previous < 0):
        raise ValueError("The prior ten must be members of the ranking slate")
    required = np.zeros_like(ids, dtype=bool)
    required[row, previous] = training_counts[prior_ten] <= 70
    shortlist = np.argsort(np.where(required, -np.inf, -admit), axis=1, kind="stable")[
        :, :10
    ]
    top = shortlist[row, np.argsort(-display[row, shortlist], 1, kind="stable")]
    full_z = np.where(seen[..., None], state_logits[row, index], 0.0)
    target_probability = _assign(display, prediction.conditional)
    p = impose_marginals(full_z, mass, target_probability)
    a, b = moments(p, mass, top)
    slots, expected = optimal_order(a[row, top], b)
    return {
        "order": ids[row, top[row, slots]],
        "independent_order": ids[row, top],
        "alpha": alpha,
        "broad": group,
        "required": required,
        "expected_ap": expected,
    }


def prepare_features(
    candidates,
    statistics,
    fields,
    valid,
    active,
    *,
    measured=None,
    positive=None,
    weak=None,
):
    """Prepare one forward pass from training-fold statistics and donor data.

    All tensors must share a device. candidates is B x 64 x 88.
    fields is B x 144 x 18, valid is B x 144, active is B x 144 x 64.
    For additional evidence, measured is B x 32 x 6, ordered by similarity,
    log1p(active count), log1p(weak count), log1p(rank), log1p(total), valid.
    The extra positive and weak memberships then each have B x 32 x 64.
    """
    import torch

    from .transport_inputs import receiver_inputs

    x, prior = receiver_inputs(candidates, statistics)
    base = fields[:, :, [0, 1, 3, 4, 2, 7, 8, 11, 12, 13, 14, 15]]
    if measured is None:
        return (
            x,
            prior,
            base,
            valid.bool(),
            active.float(),
            torch.zeros_like(active).float(),
        )
    if positive is None or weak is None or torch.any(positive.bool() & weak.bool()):
        raise ValueError("Supply disjoint additional active and weak indicators")
    extra = torch.zeros(
        (*measured.shape[:2], 12), device=fields.device, dtype=fields.dtype
    )
    extra[:, :, 0] = measured[:, :, 0] * 3.0
    extra[:, :, 1] = 10.0 * (measured[:, :, 0] - measured[:, :1, 0])
    extra[:, :, 2] = -measured[:, :, 3]
    extra[:, :, 3] = measured[:, :, 4]
    extra[:, :, 4] = (measured[:, :, 0] - measured[:, -1:, 0]) * 6.0
    extra[:, :, 5:7] = measured[:, :, 1:3]
    return (
        x,
        prior,
        torch.cat((base, extra), 1),
        torch.cat((valid.bool(), measured[:, :, 5] > 0), 1),
        torch.cat((active.float(), positive.float()), 1),
        torch.cat((torch.zeros_like(active).float(), weak.float()), 1),
    )
