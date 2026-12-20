"""Link attention, candidate context and the four witness outputs."""

from __future__ import annotations

import math
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .messages import feature_order


class Context(nn.Module):
    def __init__(self, width, drop):
        super().__init__()
        self.pre = nn.LayerNorm(width)
        self.kqv = nn.Linear(width, width * 3)
        self.project = nn.Linear(width, width)
        self.drop = nn.Dropout(0.7 * drop)
        self.ffn = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width * 2),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(width * 2, width),
        )

    def forward(self, x, valid):
        n, m, width = x.shape
        q, k, v = (
            self.kqv(self.pre(x)).reshape(n, m, 3, 4, width // 4).permute(2, 0, 3, 1, 4)
        )
        h = F.scaled_dot_product_attention(q, k, v, attn_mask=valid[:, None, None, :])
        x = x + self.drop(self.project(h.transpose(1, 2).reshape(n, m, width)))
        return x + self.ffn(x)


class Reading(nn.Module):
    def __init__(self, channels, base_width, config):
        super().__init__()
        self.config = config
        h, g, r = config["width"], config["groups"], config["relation"]
        drop = config["drop"]
        if config["use"] not in {"link", "both"}:
            raise ValueError("Expected a fitted donor, rank or selective reader")
        self.cut = base_width if config["use"] == "link" else channels
        self.stem = nn.Sequential(
            nn.Linear(self.cut, h),
            nn.LayerNorm(h),
            nn.SiLU(),
            nn.Dropout(0.53 * drop),
            nn.Linear(h, h),
        )
        self.query = nn.Linear(h, r)
        self.read = nn.Sequential(nn.Linear(32, r), nn.SiLU(), nn.Linear(r, 2 * r + g))
        self.out = nn.Sequential(
            nn.Linear(2 * r + g, h), nn.LayerNorm(h), nn.SiLU(), nn.Linear(h, h)
        )
        self.blocks = nn.ModuleList([Context(h, drop) for _ in range(config["layers"])])
        self.scale = nn.Sequential(
            nn.LayerNorm(h),
            nn.Linear(h, h),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(h, 6),
        )

    def forward(self, inputs, valid, messages, prior):
        c = self.config
        g, r = c["groups"], c["relation"]
        x = self.stem(inputs[..., : self.cut])
        b, l, s, _ = messages.shape
        seen = messages[..., 5] > 0.0
        if self.training:
            seen = seen & (torch.rand(seen.shape, device=seen.device) >= c["edge"])
        value, key, offset = self.read(messages.to(x.dtype)).split([r, r, g], dim=-1)
        query = self.query(x).unsqueeze(2)
        score = (
            (key * query).reshape(b, l, s, g, r // g).sum(-1) / math.sqrt(r // g)
            + offset
        ).float()
        score = score.masked_fill(~seen[..., None], -50.0)
        gate = score.sigmoid()
        v = value.reshape(b, l, s, g, r // g)

        def pool(weight):
            return (v * weight[..., None].to(v.dtype)).sum(2).reshape(b, l, r)

        relative = pool(score.softmax(2) * seen[..., None])
        mass = pool(gate) / (1.0 + seen.sum(-1, keepdim=True)).sqrt()
        states = torch.cat([relative, mass, torch.log1p(gate.sum(2))], -1)
        x = x + self.out(states) * seen.any(-1, keepdim=True)
        for block in self.blocks:
            x = block(x, valid)
        admission, ranking, observation, condition, g0, g1 = (
            self.scale(x).float().unbind(-1)
        )
        member, order = prior.unbind(-1)
        report = observation + 0.6 * member
        factor = report + F.logsigmoid(condition)
        a = admission + c["prior"] * member
        b = ranking + c["prior"] * order
        return (
            a + (g0 - 1.05).sigmoid() * (factor - a),
            b + (g1 - 1.44).sigmoid() * (factor - b),
            report,
            condition,
        )


def precision(device):
    if torch.device(device).type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def reader_file(directory, arm, fold=None):
    if fold is None:
        return Path(directory) / (arm + ".pt")
    return Path(directory) / "neural/full" / arm / f"fold{fold}.pt"


class Reader:
    def __init__(self, directory, arm, device, fold=None):
        self.device = torch.device(device)
        model = torch.load(
            reader_file(directory, arm, fold),
            map_location=self.device,
            weights_only=True,
        )
        if model["mode"] != "full" or model["c"]["arm"] != arm:
            raise ValueError("Mismatched donor model")
        if model["j"] != (4 if fold is None else fold):
            raise ValueError("Model fold disagrees with training data")
        self.names = model["names"]
        self.width = model["dimensions"]
        self.center = model["center"]
        self.scale = model["scale"]
        self.net = Reading(len(self.names), self.width, model["c"]).to(self.device)
        self.net.load_state_dict(model["parameters"], strict=True)
        self.net.eval()

    @torch.no_grad()
    def predict(self, panel, messages):
        keys, width = feature_order(panel)
        if width != self.width or keys != self.names:
            raise ValueError("Incompatible witness feature order")
        valid = torch.as_tensor(panel.valid, device=self.device)
        x = torch.as_tensor(panel.matrix(keys), device=self.device)
        prior = x[:, :, [keys.index("anchor"), keys.index("order")]]
        x = ((x - self.center) / self.scale).clamp_(-6.0, 6.0)
        with precision(self.device):
            result = self.net(x, valid, messages, prior)
        preds = torch.stack(result, -1).cpu().numpy()
        if not np.isfinite(preds).all():
            raise ValueError("Non-finite donor prediction")
        return preds
