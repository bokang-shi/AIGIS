"""Cofactorized molecular prediction. One query can use different structural contexts
for observation and for conditional pharmacological response at each protein.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


def tower(n, mid, d, p):
    return nn.Sequential(
        nn.Linear(n, mid, bias=False),
        nn.BatchNorm1d(mid),
        nn.SiLU(),
        nn.Dropout(p),
        nn.Linear(mid, d, bias=False),
        nn.BatchNorm1d(d),
    )


def integrate(base, z, k, temp, mode):
    # Marginalise a latent binding mode at each (compound,protein) pair. Separating
    # the response residual from observation logits prevents adding an affinity
    # bonus twice. Modes are latent components, not experimentally assigned poses.
    d, o, r, b, s, l = base.unbind(dim=1)
    p, contrast = z.float().unbind(dim=1)
    log_ob = torch.logsumexp(p / temp, dim=-1) - math.log(k)
    if mode == "multisite":
        # Integrate probability of activity given measurement. The normaliser of
        # the softmax cancels between the numerator and denominator of odds.
        w = p / temp
        q = contrast + r.unsqueeze(-1)
        a = w + F.logsigmoid(q)
        u = w + F.logsigmoid(-q)
        active = torch.logsumexp(a, dim=-1)
        response = active - torch.logsumexp(u, dim=-1)
        association = (
            d + 0.68 * temp * log_ob + 0.40 * (F.logsigmoid(response) - F.logsigmoid(r))
        )
    elif mode == "experts":
        response = r + (F.softmax(p / temp, dim=-1) * contrast).sum(-1)
        association = d + 0.70 * temp * log_ob
    elif mode == "average":
        response = r + contrast.mean(-1)
        association = d + 0.70 * p.mean(-1)
        log_ob = p.mean(-1) / temp
    else:
        raise ValueError(mode)
    return torch.stack([association, o + temp * log_ob, response, b, s, l], dim=1)


class ContextHead(nn.Module):
    def __init__(self, c, t):
        super().__init__()
        width = c["latent"]
        d = c["factor"]
        self.t = t
        self.c = c
        self.primary = nn.Linear(width, 6 * t)
        self.k = c["contexts"]
        if self.k:
            self.factors = nn.Sequential(
                nn.Linear(width, 2 * d, bias=False),
                nn.BatchNorm1d(2 * d),
                nn.SiLU(),
                nn.Dropout(c["drop"] * 0.48),
                nn.Linear(2 * d, 2 * t * self.k),
            )

    def forward(self, h):
        raw = self.primary(h).view(len(h), 6, self.t).float()
        if not self.k:
            return raw
        pair = self.factors(h).view(len(h), 2, self.t, self.k)
        return integrate(raw, pair, self.k, self.c["temperature"], self.c["readout"])


class ChemicalStates(nn.Module):
    def __init__(self, c, t):
        super().__init__()
        self.c = c
        d = c["latent"]
        self.register_buffer("bit", torch.arange(8, dtype=torch.uint8))
        self.register_buffer("mu", torch.zeros(2048))
        self.f = tower(10240, c["width"], d, c["drop"])
        self.g = tower(2048, c["graph"], d, c["drop"] * 0.92)
        self.cross = nn.Sequential(
            nn.Linear(d * 4, d // 2, bias=False),
            nn.BatchNorm1d(d // 2),
            nn.SiLU(),
            nn.Dropout(0.20),
            nn.Linear(d // 2, d),
        )
        self.interaction = nn.Sequential(nn.BatchNorm1d(d), nn.Linear(d, d, bias=False))
        self.refine = nn.ModuleList(
            [tower(d, int(d * 1.75), d, c["drop"] * 0.75) for _ in range(c["depth"])]
        )
        self.final = nn.Sequential(
            nn.BatchNorm1d(d), nn.SiLU(), nn.Dropout(c["drop"] * 0.54)
        )
        self.out = ContextHead(c, t)

    def representations(self, x, g, valid):
        c = self.c
        n = len(x)
        inp = ((x[..., None] >> self.bit) & 1).view(n, 5, 2048).float()
        if self.training:
            keep = torch.rand(n, 5, 1, device=x.device) > c["view"]
            keep[:, 0] = True
            inp = inp * keep
            valid = valid & (torch.rand(n, device=x.device) > c["mask"])
        if c["normalize"] == "perview":
            # Give sparse fingerprints the same norm as densely occupied views.
            u = F.normalize(inp, dim=2).flatten(1) * (32.0 / math.sqrt(5))
        else:
            u = F.normalize(inp.flatten(1), dim=1) * 32.0
        z = F.normalize(g.float() - self.mu, dim=1) * 32.0 * valid[:, None]
        a = self.f(F.dropout(u, c["input"], self.training))
        b = self.g(F.dropout(z, c["input"] * 1.6, self.training))
        mix = self.cross(torch.cat([a, b, (a - b).abs(), a * b], 1))
        w = torch.sigmoid(mix - 0.73) * valid[:, None]
        x = a + w * (b - a)
        x = x + c["joint"] * self.interaction(a * b) * valid[:, None]
        for layer in self.refine:
            x = x + 0.45 * layer(x)
        return self.final(x)

    def forward(self, x, g, valid):
        return self.out(self.representations(x, g, valid))


def calibration_loss(output, labels):
    # Within observed panels, pairwise regret and a within-protein hard-negative comparison.
    q, t, e, a = labels.unbind(1)
    r = output[:, 2]
    d = output[:, 4]
    c = output[:, 5]
    n, T = r.shape
    x = (
        r[q, t]
        + d[q, t] * torch.where(e == 3, 1.0, -1.0)
        + c[q, t] * ((e == 0).float() - (e == 1).float())
    )

    def grouped(index, count):
        eligible = (e != 2).float()
        win = eligible * a
        lose = eligible * (1 - a)

        def add(z):
            return x.new_zeros(count).scatter_add_(0, index, z)

        negative = add(lose * x.clamp(-16.0, 16.0).exp())
        positive = add(win * (-x).clamp(-16.0, 16.0).exp())
        gain = torch.log(
            (positive * negative).clamp_min(1.0e-25)
            / (add(win) * add(lose)).clamp_min(1.0)
        )
        valid = (positive > 0) & (negative > 0)
        return (F.softplus(0.55 + gain) * valid).sum() / n

    return grouped(q * 4 + e, n * 4) + 0.27 * grouped(t * 4 + e, T * 4)
