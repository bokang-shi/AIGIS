"""Structure-conditioned assignment of target sets to a query.

The model treats unknown interactions as missing from the recorded list.
Measured weak support is optional and enters through its own message channel.
Neither chemical donor weights nor their estimated panel coherence use an
outcome of the query. A masked set objective is used only when fitting.
"""

from __future__ import annotations

from functools import lru_cache

import torch
import torch.nn.functional as F
from torch import nn


def centre_budget(logits, k=10, temperature=0.55):
    """Smooth inclusion weights summing to k, with implicit threshold gradient."""
    if logits.ndim != 2 or k <= 0 or k >= logits.shape[1] or temperature <= 0.0:
        raise ValueError("Expected a nontrivial target count and temperature.")
    with torch.no_grad():
        lo = logits.amin(-1, keepdim=True) - 32.0 * temperature
        hi = logits.amax(-1, keepdim=True) + 32.0 * temperature
        for _ in range(24):
            mid = (lo + hi) * 0.5
            over = torch.sigmoid((logits - mid) / temperature).sum(-1, keepdim=True) > k
            lo = torch.where(over, mid, lo)
            hi = torch.where(over, hi, mid)
        cut = (lo + hi) * 0.5
        p = ((logits - cut) / temperature).sigmoid()
        v = p * (1.0 - p)
        influence = v / v.sum(1, keepdim=True).clamp_min(1.0e-12)
    shift = cut + ((logits - logits.detach()) * influence).sum(-1, keepdim=True)
    return (logits - shift) / temperature


def marginals(states, log_w):
    p = (states.float().sigmoid() * log_w.float().exp()[:, None, :]).sum(-1)
    return torch.logit(p, eps=1.0e-7)


def loss(y, states, log_w, seen, mode="conditional"):
    y = y.float()
    score = marginals(states, log_w)
    direct = (F.softplus(score) - score * y).sum(-1)
    negative = score.masked_fill(y.bool(), -1.0e4).logsumexp(1, keepdim=True)
    positive = (F.softplus(negative - score + 0.36) * y).sum(-1) / y.sum(-1).clamp_min(1.0).pow(
        0.53
    )
    if mode == "marginal":
        return (0.73 * direct + 0.27 * positive).mean()
    lp = states.float() * y.unsqueeze(-1) - F.softplus(states.float())
    ls = lp.sum(1)
    part = (lp * seen.float().unsqueeze(-1)).sum(1)
    full = -torch.logsumexp(ls + log_w, -1)
    hidden = (
        2.0 * full
        + torch.logsumexp(part + log_w, -1)
        + torch.logsumexp((ls - part) + log_w, -1)
    )
    base = 0.73 * (0.38 * direct + 0.62 * hidden) + 0.27 * positive
    if mode == "conditional":
        return base.mean()
    if mode != "budget":
        raise ValueError(mode)
    # Upweight disagreement near the actual nomination threshold while
    # retaining the likelihood gradient on every known and unknown slot.
    offset = centre_budget(score)
    soft_miss = (y * (1.0 - offset.sigmoid())).sum(-1)
    excess = (y.sum(-1) - 10.0).clamp_min(0.0)
    return (0.85 * base + 0.65 * (soft_miss - excess)).mean()


def direct_support(a, coefficients, degree, variance):
    """Per-candidate projections of sparsity-adjusted dual coefficients."""
    # a is [B, D, T], coefficients [B, D, C]. Unknown donor records
    # supply no direct testimony. Negative coefficients are interpolator
    # corrections for redundant chemistry, not weak observations.
    at = a.transpose(1, 2)
    plus = coefficients.relu()
    minus = (-coefficients).relu()
    pos = (at @ plus).float()
    neg = (at @ minus).float()
    contrast = (at @ (coefficients * degree.clamp_min(1.0).rsqrt()[..., None])).float()
    concentration = (at @ plus.square()).float().clamp_min(0.0).sqrt()
    count = (at @ a.new_ones(a.size(0), a.size(1), 1)).float().clamp_min(0.0)
    return torch.cat(
        [
            torch.asinh(20.0 * (pos - neg)),
            torch.log1p(20.0 * pos),
            torch.log1p(20.0 * neg),
            torch.asinh(20.0 * contrast),
            torch.log1p(20.0 * concentration),
            variance[:, None, :].expand(-1, a.shape[2], -1),
            count.log1p(),
        ],
        dim=-1,
    )


@lru_cache(None)
def _scales(dtype, device):
    return torch.tensor([8.0, 22.0, 48.0], device=device, dtype=dtype)


def dose_support(y, similarity, use, degree):
    gap = (similarity - similarity.masked_fill(~use, -2.0).amax(1, keepdim=True)).clamp_max(0.0)
    scale = _scales(gap.dtype, gap.device)
    wt = (gap.unsqueeze(-1) * scale).exp() * use[..., None]
    raw = y.transpose(1, 2)
    probability = (raw @ (wt / wt.sum(1, keepdim=True).clamp_min(1.0e-8))).float()
    prevalence = (raw @ wt[:, :, 1:2]).float()
    adjusted = (raw @ (wt[:, :, 1:2] * degree.clamp_min(1.0).rsqrt().unsqueeze(-1))).float()
    return torch.cat(
        [
            torch.log1p(70.0 * probability),
            torch.log1p(80.0 * prevalence),
            torch.log1p(80.0 * adjusted),
            torch.log1p(y.sum(1).unsqueeze(-1)),
        ],
        -1,
    )


def body(input_dim, mid, out, drop):
    return nn.Sequential(
        nn.Linear(input_dim, mid),
        nn.LayerNorm(mid),
        nn.SiLU(),
        nn.Dropout(drop),
        nn.Linear(mid, out),
    )


class WitnessProfiles(nn.Module):
    """Candidate-wise donor consensus and a learned conditional profile law.

    x: [B,K,88], normalised molecular predictors
    prior: [B,K] approximate retrieval logits
    notes,valid: [B,J,12], [B,J] donor attributes and availability
    active,weak: [B,J,K] binary donor annotations
    gp: [B,K,13] kernel vote fields
    dose: [B,K,12] active and weak supplemental fields
    Returns [B,K,8] profile logits and [B,8] log mixture weights.
    """

    def __init__(self, features=88, width=96, states=8, drop=0.13):
        super().__init__()
        h = width
        d = 16
        a = 64
        s = states
        self.chem = nn.Sequential(
            body(features + 25, h + 32, h, drop), nn.LayerNorm(h), nn.SiLU()
        )
        self.identity = nn.Linear(h, d)
        self.relevance = nn.Linear(h, 2)
        self.weight = nn.Linear(h, 1)
        self.sender = body(12 + 7 + 2 * (d + 3), 80, a, 0.08)
        self.support = nn.Linear(a, s)
        self.aggregate = nn.Linear(a, d)
        self.recv = body(h * 2 + 2 * d + 2 * s + 4, h + 32, h, drop)
        self.readout = body(h * 2, 112, d + 4, drop)
        self.law = body(2 * h, 80, s, 0.12)
        self.token = nn.Linear(a, 1)
        self.distance = nn.Parameter(
            torch.tensor([0.35, 0.70, 1.25, 2.1, 0.23, 0.65, 1.15, 2.5])
        )
        self.polarity = nn.Parameter(
            torch.tensor([-0.8, -0.5, -0.4, -0.5, 0.35, 0.22, 0.65, 0.1])
        )
        self.register_buffer(
            "windows", torch.eye(7).repeat_interleave(torch.tensor([24] * 6 + [128]), dim=0)
        )
        if states != 8:
            raise ValueError("The default distance geometry uses eight heads.")

    def forward(self, x, prior, notes, valid, active, weak, gp, dose):
        h = self.chem(torch.cat([x, gp, dose], -1))
        b, k, _c = h.shape
        identity = self.identity(h)
        attention = self.relevance(h).float().transpose(1, 2).softmax(-1)
        context = (attention @ h).float()
        belief = (self.weight(h).squeeze(-1).float() + 0.55 * prior).sigmoid()
        a = active.float()
        w = weak.float()

        def project(y, p):
            count = y.sum(-1, keepdim=True)
            mean = (y @ identity).float() / (1.0 + count)
            hit = (y @ p.unsqueeze(-1)).float()
            return torch.cat(
                [
                    mean,
                    count.log1p(),
                    torch.log1p(30.0 * hit),
                    torch.log1p(30.0 * hit / (1.0 + count)),
                ],
                -1,
            )

        window = self.windows[: notes.shape[1]][None].expand(b, -1, -1)
        donor = self.sender(
            torch.cat([notes, window, project(a, belief), project(w, 1.0 - belief)], -1)
        )
        support = (
            self.support(donor).float()
            + notes[..., 1:2] * self.distance
            + notes[..., 3:4] * self.polarity
        )
        weights = support.masked_fill(~valid[:, :, None], -1.0e4).softmax(1)
        centers = (weights.transpose(1, 2) @ donor).float()
        log_w = (
            self.law(context.flatten(1)).float() + self.token(centers).squeeze(-1).float()
        ).log_softmax(-1)
        direct = (a.transpose(1, 2) @ weights).float()
        negative = (w.transpose(1, 2) @ weights).float()
        pos = torch.log1p(60.0 * direct)
        neg = torch.log1p(60.0 * negative)
        # A second support channel: a witness can transfer evidence when
        # its *other* records agree with the rest of the proposed profile.
        # Remove self contributions exactly before forming the relay.
        concentration = weights.mean(2, keepdim=True)

        def relay(y):
            scale = concentration / (y.sum(-1, keepdim=True).clamp_min(2.0) - 1.0)
            mixed = (y.transpose(1, 2) @ ((y @ identity).float() * scale)).float()
            own = (y.transpose(1, 2) @ scale).float()
            return (mixed - own * identity.float()) / (0.05 + own)

        rp = relay(a)
        rw = relay(w)
        query = context[:, 0:1].expand(-1, k, -1)
        stats = torch.stack(
            [a.sum(1).log1p(), w.sum(1).log1p(), pos.amax(-1), neg.amax(-1)], -1
        )
        v = self.recv(torch.cat([h, query, rp, rw, pos, neg, stats], -1))
        out = self.readout(torch.cat([v, h], -1)).float()
        state = (
            self.aggregate(centers).float() @ out[:, :, :-4].transpose(1, 2)
        ).float().transpose(1, 2) / 4.0
        gain = pos * out[:, :, -3:-2].sigmoid() - neg * out[:, :, -2:-1].sigmoid()
        bias = 0.66 * prior.unsqueeze(-1) + out[:, :, -4:-3]
        return bias + gain + state * out[:, :, -1:].sigmoid() * 2.0, log_w
