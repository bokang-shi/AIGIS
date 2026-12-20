"""Optional PyTorch components for supervised receptor contrasts.

These functions operate on tensors supplied by the caller. The label of an
unmeasured interaction is unknown and must never be interpreted as weak.
"""

from __future__ import annotations

import torch
from torch.nn import functional as F


def receptor_contrast(ligand, left, right, *, modulation=None, gate=0.0, scale=None):
    """Return signed response and unadjusted left-target readout.

    ligand has shape (batch, hidden). left and right have shape
    (batch, heads, hidden + 1), with intercept in the last column. The
    modulation term depends on the sum of the two receptor vectors and
    hence leaves the antisymmetry of the difference intact. Optional
    scale has shape (batch, 1) and is supplied by the query encoder.
    """
    if left.shape != right.shape or left.ndim != 3 or ligand.ndim != 2:
        raise ValueError("expected paired receptor tensors and a ligand matrix")
    if left.size(0) != ligand.size(0) or left.size(-1) != ligand.size(-1) + 1:
        raise ValueError("receptor and ligand dimensions disagree")
    diff = left - right
    features = diff[..., :-1]
    if gate:
        if modulation is None:
            raise ValueError("a nonzero gate requires modulation parameters")
        shared = left[..., :-1] + right[..., :-1]
        features = features * (1.0 + gate * torch.tanh(modulation * shared))
    margin = (ligand[:, None, :] * features).sum(-1) + diff[..., -1]
    if scale is not None:
        margin = margin / scale
    local = (ligand * left[:, 0, :-1]).sum(-1) + left[:, 0, -1]
    return margin, local


def recognition_losses(
    observation,
    conditional,
    target,
    active,
    px,
    *,
    dose_weight,
    gain,
    factor,
    weak_discount,
    observation_weight,
    detach=False,
):
    """Return the joint record and measured response losses.

    Each row refers to one measured protein under one endpoint. Both score
    matrices have shape (batch, target_count). target, active and px are
    vectors. active is 0 or 1. Missing continuous potency is encoded as NaN.
    The denominator of the retrieval loss contains every candidate. The
    measured-response loss uses the observed protein alone.
    """
    if observation.ndim != 2 or conditional.shape != observation.shape:
        raise ValueError("expected observation and response matrices")
    if any(v.shape != (len(observation),) for v in (target, active, px)):
        raise ValueError("one measured target per row required")
    if not torch.all((active == 0) | (active == 1)):
        raise ValueError("the measured response label must be zero or one")
    t = target.long()
    polarity = 2.0 * active.float() - 1.0
    response = conditional.gather(1, t[:, None]).squeeze(1)
    measured = F.softplus(-polarity * response)
    amount = torch.nan_to_num(px - 6.0, nan=0.0).clamp(-2.0, 2.0)
    measured = measured + dose_weight * torch.isfinite(px) * F.smooth_l1_loss(
        response, gain * amount, reduction="none"
    )
    h = conditional.detach() if detach else conditional
    score = observation + factor * F.logsigmoid(polarity[:, None] * h)
    weight = 1.0 - weak_discount * (1.0 - active.float())
    joint = (weight * F.cross_entropy(score, t, reduction="none")).mean()
    joint = joint + observation_weight * F.cross_entropy(observation, t)
    return torch.stack((joint, measured.mean()))


def contrast_losses(
    active_margin,
    opposite_positive,
    opposite_negative,
    predicted_a,
    predicted_b,
    measured_a,
    measured_b,
    active_gap,
    *,
    offset,
    gain,
    temperature,
    orientation,
    repulsion,
    slope,
    partial,
    level,
):
    """Single-head losses for active/weak, reversal and quantitative change.

    active_margin compares an active protein with a measured weak protein.
    Its optional potency difference is active_gap (NaN if censored).
    opposite_positive and opposite_negative are predictions for two
    compounds with opposite activity on the same ordered receptor pair.
    The quantitative terms compare two exact potency differences obtained
    in a single study. Pass these losses separately to the task weighting
    scheme, together with single-receptor and retrieval losses.
    """
    pair = F.softplus(-active_margin)
    if offset:
        dose = torch.nan_to_num(active_gap, nan=1.0).clamp(0.3, 3.0)
        pair = pair + offset * F.smooth_l1_loss(
            active_margin, gain * dose, reduction="none"
        )
    reversal = F.softplus((opposite_negative - opposite_positive) * temperature)
    reversal = reversal + orientation * (
        F.softplus(-opposite_positive) + F.softplus(opposite_negative)
    )
    if repulsion:
        reversal = reversal + repulsion * F.smooth_l1_loss(
            opposite_positive, -opposite_negative, reduction="none"
        )
    change = predicted_a - predicted_b
    observed = (measured_a - measured_b).clamp(-3.0, 3.0)
    fit = F.smooth_l1_loss(change, gain * observed, reduction="none")
    order = F.softplus(-change * torch.sign(observed)) * observed.abs().clamp(0.0, 1.5)
    value = slope * fit + (1.0 - slope) * order
    for prediction, actual in [(predicted_a, measured_a), (predicted_b, measured_b)]:
        value = value + 0.5 * partial * F.softplus(-prediction * torch.sign(actual))
        value = value + 0.5 * level * F.smooth_l1_loss(
            prediction, gain * actual.clamp(-3.0, 3.0), reduction="none"
        )
    return torch.stack((pair.mean(), reversal.mean(), value.mean()))
