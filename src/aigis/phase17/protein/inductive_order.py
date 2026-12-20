"""Residual scoring and allocation for target-inductive pharmacological ranking.

The groups are previously unobserved receptors with no shared donor domain,
previously unobserved receptors with a donor domain, and directly measured
receptors. All transformations are shared and invariant to protein labels.
The query-specific adjustment uses the current molecule only.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

OBSERVATION_FIELDS = (
    "raw",
    "direct",
    "conditional",
    "donor_conditional",
    "seq",
    "relation",
    "chemical_v",
    "profile_v",
    "chemical_a",
    "profile_a",
    "chemical_residual",
    "profile_residual",
)
TARGET_FIELDS = (
    "support_o",
    "support_s",
    "category_o",
    "category_s",
    "stem",
    "spread",
    "direct_mean",
    "link_mass",
    "link_concentration",
    "max_seq",
    "max_esm",
    "prevalence",
    "active_ratio",
    "weak_ratio",
    "count",
    "shared",
)


class Components(NamedTuple):
    features: torch.Tensor
    context: torch.Tensor
    prior: torch.Tensor
    category: torch.Tensor
    support: torch.Tensor
    lift: torch.Tensor


def evidence_view(raw, meta, proximity):
    """Convert sparse candidate tables into common scores and order-invariant scene summaries."""
    if raw.ndim != 4 or raw.shape[1] != 3 or raw.shape[-1] != len(OBSERVATION_FIELDS):
        raise ValueError(
            "Expected [compounds, three strata, candidates, evidence fields]"
        )
    if meta.shape != raw.shape[:-1] + (len(TARGET_FIELDS),) or proximity.shape != (
        len(raw),
        6,
    ):
        raise ValueError(
            "Candidate attributes or molecular proximity have the wrong shape"
        )
    s, direct, act, transfer, seq, rel, c, p, a, l, ec, ep = raw.unbind(-1)
    (
        so,
        ss,
        go,
        gs,
        mu,
        sd,
        dmu,
        mass,
        con,
        seqpeak,
        esmpeak,
        freq,
        rate,
        uncertain,
        n,
        overlap,
    ) = meta.unbind(-1)
    if torch.any(ss <= 0.0) or torch.any(gs <= 0.0) or torch.any(sd <= 0.0):
        raise ValueError("Reference scales must be positive")
    support = (s - so) / ss
    category = (s - go) / gs
    mixed = 0.25 * (c + p + a + l)
    lift = torch.log1p(20.0 * mixed.clamp_min(0.0))
    # Candidate-specific exposure and mark. Activity residuals are relative to
    # each donor's active rate under the identical exposure and degree weights.
    activity = (ec + ep) / (c + p + 0.10)
    challenge = (a + l - c - p) / (c + p + 0.10)
    rarity = torch.sqrt(freq + 0.0025)
    conf = torch.log1p(mixed / rarity)
    activation = (act - transfer) / 2.0
    dscore = s - 0.30 * act
    warm = (n > 0.0).to(s.dtype)
    z = (s - mu) / sd
    mark = torch.log1p(10.0 * (a + l).clamp_min(0.0))
    observed = torch.log1p(10.0 * (c + p).clamp_min(0.0))
    change = torch.log1p(10.0 * c.clamp_min(0.0)) - torch.log1p(10.0 * p.clamp_min(0.0))
    x = torch.stack(
        [
            support,
            category,
            s * 0.25,
            z * 0.5,
            direct * 0.25,
            (direct - dmu) * 0.4,
            (seq - dscore) * 0.35,
            (rel - dscore) * 0.35,
            (direct - dscore) * 0.35,
            act * 0.4,
            transfer * 0.4,
            activation,
            lift,
            observed,
            mark,
            conf,
            activity,
            challenge,
            change,
            seqpeak * 3.0,
            esmpeak * 2.0,
            con,
            torch.log1p(n) * 0.25,
            warm,
            overlap,
            rate,
            uncertain,
            mass,
        ],
        -1,
    ).clamp(-6.0, 6.0)
    near = proximity.clone()
    near[:, ::2] = (near[:, ::2] - 0.55) * 5.0
    near[:, 1::2] = near[:, 1::2] * 10.0
    top, ix = torch.topk(category, min(3, category.shape[-1]), dim=2)
    peak = top[:, :, 0]
    gap = peak - top[:, :, -1]

    def pick(a):
        return a.gather(-1, ix[:, :, :1]).squeeze(2)

    summary = torch.cat(
        [
            near,
            peak,
            gap,
            pick(support),
            pick(direct) * 0.25,
            pick(lift),
            pick(activity),
            lift.max(2).values,
            conf.max(2).values,
            pick(rate),
        ],
        1,
    ).clamp(-6.0, 6.0)
    return Components(x, summary, 0.5 * (category + support), category, support, lift)


class InductiveOrder(nn.Module):
    """Learn local ranks separately from cross-group support probabilities."""

    def __init__(self, width=24, cap=3.0, dropout=0.20):
        super().__init__()
        self.cap = cap
        self.context = nn.Sequential(
            nn.Linear(33, width), nn.SiLU(), nn.Dropout(dropout)
        )
        self.gate = nn.Sequential(
            nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 3)
        )
        self.lin = nn.Linear(28, 1, bias=False)
        self.hidden = nn.Sequential(
            nn.Linear(28, width), nn.SiLU(), nn.Dropout(dropout)
        )
        self.mixer = nn.Sequential(
            nn.Linear(width * 3, width),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(width, 1),
        )
        for mod in (self.lin, self.gate[-1], self.mixer[-1]):
            nn.init.zeros_(mod.weight)
            if mod.bias is not None:
                nn.init.zeros_(mod.bias)

    def forward(self, x: Components):
        scene = self.context(x.context)
        z = self.hidden(x.features)
        gap = z - z.mean(2, keepdim=True)
        body = torch.cat((z, gap, scene[:, None, None, :].expand_as(z)), dim=-1)
        direct = self.lin(x.features) + self.mixer(body)
        residual = self.cap * torch.tanh(direct.squeeze(-1) / self.cap)
        shift = self.gate(scene)
        return residual, shift - shift.mean(1, keepdim=True)


def within_loss(local, labels, support_weight=0.25):
    """One loss per eligible query and stratum, equal weight per represented stratum."""
    positive = labels > 0
    weak = labels < 0
    npos = positive.sum(2)
    use = npos > 0

    def balanced(y, valid):
        per_group = (y * valid).sum(0) / valid.sum(0).clamp_min(1)
        return per_group.sum() / valid.any(0).sum().clamp_min(1)

    retrieve = -(positive * F.log_softmax(local, dim=2)).sum(2) / npos.clamp_min(1)
    # Measured negatives supplement recorded target retrieval only where present.
    mixed = use & weak.any(2)
    opponent = (weak * local).sum(2) / weak.sum(2).clamp_min(1)
    prefer = (positive * local).sum(2) / npos.clamp_min(1)
    return balanced(retrieve, use) + support_weight * balanced(
        F.softplus(opponent - prefer), mixed
    )


def allocation_loss(logits, presence, weight):
    """Class-balanced cross entropy on historical pseudo-recipients."""
    x = presence.to(logits.dtype) * weight[None, :]
    return -(F.log_softmax(logits, dim=1) * x).sum() / x.sum().clamp_min(1.0e-8)


def preserve_slots(template, order):
    """Use the reference group interleaving and the independently optimized ranks.

    Inputs are common-shape per-group scores. Returned indices index the flattened
    group-then-candidate tensor. Each source keeps exactly the same slots.
    """
    if template.ndim != 3 or template.shape != order.shape:
        raise ValueError("Ranking tensors must match")
    n, k, m = template.shape
    perm = template.argsort(dim=2, descending=True, stable=True)
    inverse = perm.argsort(2)
    best = order.argsort(dim=2, descending=True, stable=True)
    dest = best.gather(2, inverse)
    offset = torch.arange(k, device=template.device)[None, :, None] * m
    sequence = template.reshape(n, -1).argsort(dim=1, descending=True, stable=True)
    return (dest + offset).reshape(n, -1).gather(1, sequence)
