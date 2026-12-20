"""Rescore a target by the evidence it adds relative to the leading alternatives."""

from .broadfields import structural
from .broadlearn import features
from .broadlinks import resources
from .publicfit import ten
from functools import lru_cache
from torch import nn
import math
import numpy as np
import torch

NMSG = 12


@lru_cache(1)
def graph(era):
    _, edge, links, cls, org, kind = resources(era)
    index, seq, esm, func = structural()
    group = np.stack([cls, org, kind], -1)
    return (
        ten(edge),
        ten(links.astype("f")),
        ten(group),
        ten(index),
        ten(np.stack([seq, esm, func], 2)),
    )


def relation(db, j):
    edges, scores, groups, idx, sim = db
    a = j[:, :, None]
    b = j[:, None, :NMSG].contiguous()
    v = scores[edges[b, a]]
    e = (groups[a] == groups[b]).float()
    x = idx[a]
    y = idx[b]
    keep = (x >= 0) & (y >= 0)
    h = sim[x, y] * keep[:, :, :, None]
    return torch.cat([v, e, h, keep.float()[:, :, :, None]], -1)


def scale(raw, param):
    med, span, mean, std = param
    val = torch.asinh((raw - med) / span)
    return ((val - mean) / std).clamp(-6.0, 6.0)


class Donors(nn.Module):
    def __init__(self, p):
        super().__init__()
        d = p["dim"]
        self.h = h = p["heads"]
        self.u = u = p["latent"]
        self.g = p["edge"]
        self.q = nn.Linear(d, h * u)
        self.kv = nn.Linear(d, h * u * 2)
        self.bias = nn.Sequential(nn.Linear(13, 24), nn.SiLU(), nn.Linear(24, h * 2))
        self.null = nn.Linear(d, h)
        self.out = nn.Sequential(
            nn.Linear(h * (u + 2), d), nn.SiLU(), nn.Dropout(p["drop"]), nn.Linear(d, d)
        )
        self.norm = nn.LayerNorm(d)
        self.ref = nn.Sequential(
            nn.Linear(d, d), nn.SiLU(), nn.Dropout(p["drop"]), nn.Linear(d, d)
        )
        self.final = nn.LayerNorm(d)
        avail = {
            "none": [],
            "assay": [1, 4, 5],
            "active": [0, 2, 3],
            "bio": list(range(6, 13)),
        }
        flag = torch.zeros(13)
        flag[avail.get(self.g, list(range(13)))] = 1.0
        self.register_buffer("show", flag)

    def forward(self, x, rel):
        b, n, _ = x.shape
        q = self.q(x).reshape(b, n, self.h, self.u).transpose(1, 2)
        k, v = (
            self.kv(x[:, :NMSG])
            .reshape(b, NMSG, 2, self.h, self.u)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        logits = q @ k.transpose(-1, -2) / math.sqrt(self.u)
        if self.g != "none":
            rights = rel if self.g != "shuffle" else rel.roll(3, 2)
            r = self.bias(rights * self.show).permute(0, 3, 1, 2)
            inc, sign = r.chunk(2, 1)
            logits = logits + inc
        mask = torch.eye(n, NMSG, dtype=torch.bool, device=x.device)[None, None]
        null = self.null(x).transpose(1, 2)[:, :, :, None]
        w = torch.softmax(torch.cat([logits.masked_fill(mask, -1.0e4), null], -1), -1)[
            :, :, :, :NMSG
        ]
        vote = w if self.g == "none" else w * (1.0 + torch.tanh(sign))
        y = vote.to(v.dtype) @ v
        msg = (
            torch.cat(
                [y, w.sum(-1, keepdim=True), w.square().sum(-1, keepdim=True)], -1
            )
            .transpose(1, 2)
            .flatten(2)
        )
        z = self.norm(x + self.out(msg))
        return self.final(z + self.ref(z))


class Rank(nn.Module):
    def __init__(self, p, names):
        super().__init__()
        self.p = p
        idx = features(names, p["group"])
        self.register_buffer("ix", torch.tensor(idx, dtype=torch.int64))
        D = p["dim"]
        d = p["drop"]
        self.fc = nn.Sequential(
            nn.Linear(len(idx), D),
            nn.LayerNorm(D),
            nn.SiLU(),
            nn.Dropout(d * 0.6),
            nn.Linear(D, D),
            nn.LayerNorm(D),
            nn.SiLU(),
        )
        self.message = nn.ModuleList([Donors(p) for _ in range(p["depth"])])
        self.out = nn.Sequential(
            nn.Linear(D + 16, D), nn.SiLU(), nn.Dropout(d), nn.Linear(D, 1)
        )
        self.intercept = nn.Parameter(torch.tensor(-1.7))

    def forward(self, z, prior, rel=None):
        x = self.fc(z.index_select(2, self.ix))
        for op in self.message:
            x = op(x, rel)
        return (
            self.out(torch.cat([x, z.index_select(2, self.ix[:16])], 2))
            .squeeze(2)
            .float()
            + self.p["offset"] * prior
            + self.intercept
        )


def needs(net):
    return net.p["depth"] and net.p["edge"] != "none"


def restore(path):
    v = torch.load(path, map_location="cuda", weights_only=True)
    m = Rank(v["parameters"], v["names"])
    m.load_state_dict(v["model"])
    m.cuda().eval()
    return m, v["norm"], v["names"]


@torch.no_grad()
def predict(era, items, idx, x, names):
    if not items:
        return {}
    raw = ten(np.ascontiguousarray(x))
    pri = torch.log(raw[:, :, names.index("knn_hybrid")].clamp(1.0e-16))
    rel = (
        relation(graph(era), ten(idx.astype("i8")))
        if any(needs(m) for m, _, _ in items.values())
        else None
    )
    out = {}
    for key, (m, norm, ns) in items.items():
        assert ns == names
        z = scale(raw, norm).half().float()
        out[key] = m(z, pri, rel).cpu().numpy()
    return out
