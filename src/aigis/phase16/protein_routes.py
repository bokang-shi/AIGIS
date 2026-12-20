"""Receptor-conditioned routing of representation-specific residuals.
Molecular experts and physical or functional views share a matched latent space.
Pass only training-derived descriptor matrices aligned with the protein columns.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .chemical_states import ChemicalStates


class Facet(ChemicalStates):
    """Six response channels, plus three gated molecular-view interactions."""

    def __init__(self, c, targets, descriptors):
        if c["contexts"]:
            raise ValueError("The direct molecular trunk is used for this comparison")
        super().__init__(c, targets)
        d = c["latent"]
        k = c["rank"]
        if descriptors.shape[0] != targets or descriptors.ndim != 2:
            raise ValueError("Expected one descriptor row per protein")
        # A seed-independent physiological comparison can replace all true
        # descriptors by the same matrix permuted across targets.
        self.register_buffer("descriptors", descriptors.float().clone())
        self.k = k
        self.keys = nn.Sequential(
            nn.Linear(descriptors.shape[1], 384, bias=False),
            nn.LayerNorm(384),
            nn.SiLU(),
            nn.Linear(384, 3 * k, bias=False),
        )
        self.free = nn.Parameter(torch.randn(targets, 3 * k) * 0.08)
        self.router = nn.Sequential(
            nn.Linear(d * 4, 384, bias=False),
            nn.BatchNorm1d(384),
            nn.SiLU(),
            nn.Dropout(0.18),
            nn.Linear(384, 3 * k),
        )

        def projection():
            return nn.Sequential(
                nn.SiLU(),
                nn.Linear(d, 3 * k, bias=False),
                nn.BatchNorm1d(3 * k),
                nn.Dropout(0.22),
            )

        self.one = projection()
        self.two = projection()
        self.local = projection()
        self.condition = nn.Parameter(torch.randn(targets, 3 * k) * 0.14)
        self.default = nn.Parameter(torch.zeros(3, targets))
        self.scales = nn.Parameter(torch.tensor([1.2, 1.0, 0.7]))
        self.keep = nn.Parameter(torch.tensor([-0.28, -0.36, -0.08]))

    def packets(self, x, g, valid):
        n = len(x)
        c = self.c
        fp = ((x[..., None] >> self.bit) & 1).view(n, 5, 2048).float()
        if self.training:
            keep = torch.rand(n, 5, 1, device=x.device) > c["view"]
            keep[:, 0] = True
            fp = fp * keep
            valid = valid & (torch.rand(n, device=x.device) > c["mask"])
        u = F.normalize(fp, dim=2).flatten(1) * (32.0 / math.sqrt(5))
        z = F.normalize(g.float() - self.mu, dim=1) * 32.0 * valid[:, None]
        a = self.f(F.dropout(u, c["input"], self.training))
        b = self.g(F.dropout(z, c["input"] * 1.6, self.training))
        cross = torch.cat([a, b, (a - b).abs(), a * b], 1)
        mix = self.cross(cross)
        w = torch.sigmoid(mix - 0.73) * valid[:, None]
        h = a + w * (b - a)
        h = h + c["joint"] * self.interaction(a * b) * valid[:, None]
        for m in self.refine:
            h = h + 0.45 * m(h)
        return a, b, self.final(h), cross, valid

    def forward(self, x, g, valid, explain=False):
        a, b, h, cross, valid = self.packets(x, g, valid)
        raw = self.out(h)

        def view(z):
            return z.reshape(len(z), 3, self.k).transpose(0, 1)

        def compare(q, p):
            return torch.bmm(view(q), p.transpose(1, 2)).transpose(0, 1).float()

        def normal(x):
            return F.normalize(view(x).float(), dim=-1, eps=1e-5)

        f = self.c["bio"]
        bio = normal(self.keys(self.descriptors))
        keys = normal(self.free)
        # Orthogonal or conflicting ligand sources can receive different gates
        # for the same query. Every expert shares one scale within its channel.
        combined = F.normalize(keys + f * bio, dim=2)
        rec = F.normalize(normal(self.condition) + f * bio, dim=2)
        if self.c["gate"] == "dynamic":
            gate = compare(self.router(cross), rec)
        elif self.c["gate"] == "molecule":
            gate = self.router(cross).view(len(x), 3, self.k).mean(
                2, keepdim=True
            ) * math.sqrt(self.k)
        else:
            gate = 0.0
        rate = torch.sigmoid(gate + self.default[None]) * valid[:, None, None]
        x1 = compare(self.one(a), combined)
        x2 = compare(self.two(b), combined)
        z = compare(self.local(h), combined)
        l = torch.sigmoid(self.keep)[None, :, None]
        delta = (l * z + (1.0 - l) * (x1 + rate * (x2 - x1))) * self.scales[
            None, :, None
        ]
        out = torch.cat([raw[:, :3] + delta, raw[:, 3:]], 1)
        if explain:
            return out, rate, delta
        return out


def complementary_loss(y, sign, labels, weight, cfg):
    """Compete against non-recorded proteins once across repeated source records.
    A weak competitor for selectivity must have a matched measured value.
    """
    q, t, e, a = labels.unbind(1)
    n, _, _targets = y.shape
    d, o, r, domain, shift, _lane = y.unbind(1)
    sign = sign[:, None]
    v = 0.58 * (d + domain * sign) + 0.42 * (o + F.logsigmoid(r + sign * shift))
    positive = a.float()
    # Repeated claims of activity from two assays should not multiply retrieval weight.
    mask = v.new_zeros(v.shape)
    mask.index_put_((q, t), positive, accumulate=True)
    observed = mask > 0.0
    count = observed.sum(1).clamp(min=1)
    cost = positive * weight[t] / (mask[q, t].clamp(min=1) * count[q])
    # Pair each active with the log mass of unlisted competitors instead of
    # pitting multiple actives against each other.
    rivals = torch.logsumexp(v.masked_fill(observed, -1.0e4), 1)
    risk = F.softplus(rivals[q] - v[q, t] + cfg["margin"])
    loss = (cost * risk).sum() / n
    # Direct discrimination under the retrieval logit, masked to the same endpoint.
    m = (e != 2).float()
    pos = positive * m
    neg = (1.0 - positive) * m
    i = q * 4 + e

    def pool(a):
        return v.new_zeros(n * 4).scatter_add_(0, i, a)

    logit = (v[q, t] * 0.8).clamp(-14.0, 14.0)
    z = pool(neg * logit.exp())
    h = pool(pos * (-logit).exp())
    den = pool(pos) * pool(neg)
    select = (torch.log1p(z * h * 1.5 / den.clamp_min(1.0)) * (den > 0.0)).sum() / n
    return loss, select
