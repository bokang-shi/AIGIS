"""Latent sets of co-reported molecular targets, trained on recorded memberships.

Each component predicts independent target records conditional on one shared
query state. Inference marginalises that state from chemistry and reference
evidence alone. Only the loss sees a partial recorded profile. Neither the
states nor their probabilities are identified assay participation probabilities.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


def marginal(state_logit, log_weights):
    p = (state_logit.float().sigmoid() * log_weights.float().exp()[:, None, :]).sum(-1)
    return torch.logit(p, eps=1.0e-7)


def likelihood(y, states, weights, visible):
    """Independent, whole profile and symmetric masked conditional losses.

    The latter is -log p(hidden | visible) -log p(visible | hidden).
    Under one component or identical components all three losses coincide.
    The visible mask may select any held-out labels during training. Both
    halves cover all slots exactly once as prediction targets.
    """
    weights = weights.float()
    y = y.float()
    states = states.float()
    logits = marginal(states, weights)
    independent = (F.softplus(logits) - y * logits).sum(-1)
    log_terms = states * y[..., None] - F.softplus(states)
    full = log_terms.sum(1)
    left = (log_terms * visible[..., None].float()).sum(1)
    joint = -torch.logsumexp(weights + full, -1)
    conditional = 2.0 * joint + torch.logsumexp(weights + left, -1)
    conditional = conditional + torch.logsumexp(weights + (full - left), -1)
    return independent, joint, conditional, logits


def objective(y, states, weights, visible, mode):
    """Use a common noncompeting-positive ranking loss in all matched arms."""
    independent, joint, masked, logits = likelihood(y, states, weights, visible)
    if mode == "marginal":
        fit = independent
    elif mode == "whole":
        fit = 0.38 * independent + 0.62 * joint
    elif mode == "conditional":
        fit = 0.38 * independent + 0.62 * masked
    elif mode == "combined":
        fit = 0.34 * independent + 0.33 * (masked + joint)
    else:
        raise ValueError(mode)
    other = logits.masked_fill(y.bool(), -1.0e4).logsumexp(1, keepdim=True)
    pair = (F.softplus(other - logits + 0.36) * y).sum(-1)
    pair = pair / y.sum(1).clamp_min(1.0).pow(0.53)
    return (0.73 * fit + 0.27 * pair).mean()


def subnet(width, hidden, output, drop=0.0):
    return nn.Sequential(
        nn.Linear(width, hidden),
        nn.LayerNorm(hidden),
        nn.SiLU(),
        nn.Dropout(drop),
        nn.Linear(hidden, output),
    )


class ProfileMixture(nn.Module):
    """Eight exchangeable profile explanations and one common target encoder.

    Inputs are target descriptors [B,K,88], prior logits [B,K], witness
    metadata [B,W,12], availability [B,W] and positive and measured-weak
    membership matrices [B,W,K]. The first six windows hold 24 molecular
    witnesses each. Optionally append 32 assay-filtered witnesses. Channels
    1 and 3 in the metadata encode the relative similarity and log breadth.
    """

    def __init__(self, features=88):
        super().__init__()
        h, a, r, s = 80, 64, 12, 8
        self.target = nn.Sequential(
            subnet(features, 96, h, 0.13), nn.LayerNorm(h), nn.SiLU()
        )
        self.context = nn.Linear(h, 2)
        self.notes = nn.Linear(h, r)
        self.witness = subnet(12 + 7 + 2 * r + 6, 64, a, 0.075)
        self.profiles = nn.Linear(a, s)
        self.gating = subnet(2 * h, 64, s, 0.08)
        self.mass = nn.Linear(a, 1)
        self.anchor = subnet(a, s * 2, r)
        self.body = subnet(h * 3 + 2 * s + 6, 112, h, 0.12)
        self.offset = subnet(h * 2, 96, 1 + r + 2, 0.14)
        self.register_buffer(
            "source",
            torch.eye(7).repeat_interleave(
                torch.tensor([24, 24, 24, 24, 24, 24, 32]), dim=0
            ),
        )
        self.register_buffer(
            "distance", torch.tensor([0.58, 1.0, 1.85, 3.1, 0.75, 1.6, 2.8, 0.27])
        )
        self.register_buffer(
            "breadth",
            torch.tensor([-0.82, -0.40, -0.15, -0.52, 0.12, 0.35, 0.18, -0.06]),
        )

    def forward(self, x, prior, metadata, available, positive, weak):
        h = self.target(x)
        B, K, _ = h.shape
        W = metadata.size(1)
        if W not in (144, 176):
            raise ValueError(
                "Use six 24-ligand windows and optionally one 32-ligand window"
            )
        donors = self.source[:W][None].expand(B, -1, -1)
        context = self.context(h).transpose(1, 2).float().softmax(-1) @ h
        codes = self.notes(h)
        support = prior.float().sigmoid().unsqueeze(-1)

        def pool(e):
            total = e.sum(-1, keepdim=True)
            inv = 1.0 / (1.0 + total)
            projected = (e @ codes).float() * inv
            weighted = (e @ support).float()
            return torch.cat(
                (
                    projected,
                    total.log1p(),
                    (30.0 * weighted).log1p(),
                    (30.0 * weighted * inv).log1p(),
                ),
                -1,
            )

        a, w = positive.float(), weak.float()
        desc = torch.cat([metadata, donors, pool(a), pool(w)], -1)
        message = self.witness(desc)
        logits = self.profiles(message).float()
        logits = (
            logits
            + metadata[..., 1:2] * self.distance
            + metadata[..., 3:4] * self.breadth
        )
        evidence = logits.masked_fill(~available[..., None], -1.0e4).softmax(1)
        profiles = evidence.transpose(1, 2) @ message
        weights = (
            self.gating(context.flatten(1)).float()
            + self.mass(profiles).squeeze(-1).float()
        )
        weights = weights.log_softmax(-1)
        pos = (a.transpose(1, 2) @ evidence).float()
        neg = (w.transpose(1, 2) @ evidence).float()
        logp = (60.0 * pos).log1p()
        logn = (60.0 * neg).log1p()
        summary = torch.stack(
            [
                a.sum(1).log1p(),
                w.sum(1).log1p(),
                logp.mean(-1),
                logn.mean(-1),
                logp.amax(-1),
                logn.amax(-1),
            ],
            -1,
        )
        cloud = context.flatten(1)[:, None, :].expand(-1, K, -1)
        local = self.body(torch.cat([h, cloud, logp, logn, summary], -1))
        u = self.offset(torch.cat([h, local], -1)).float()
        relation = (
            u[:, :, 1:-2] @ self.anchor(profiles).transpose(1, 2)
        ).float() / math.sqrt(12.0)
        concordance = u[:, :, -2:-1].sigmoid() * logp - u[:, :, -1:].sigmoid() * logn
        base = u[:, :, :1] + 0.68 * prior[..., None]
        return base + relation + concordance, weights
