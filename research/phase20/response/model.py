"""Endpoint location and scale outputs for the published research code paths."""
from __future__ import annotations

import torch
from torch import nn

from research.phase19.response.model import MoleculeResponse


class EndpointModel(MoleculeResponse):
    """Use the same trained representation and decode all four pharmacological heads."""

    def __init__(self, variant: str):
        super().__init__()
        if variant not in ("moleculeV", "ladder", "concert"):
            raise ValueError("Unsupported variant.")
        self.channels = variant == "concert"
        if self.channels:
            self.allocate = nn.Linear(192, 8)
            self.gate = nn.Sequential(nn.Linear(448, 96), nn.SiLU(), nn.Linear(96, 40))
            self.gain = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 64, bias=False))
            self.vector = nn.Parameter(torch.empty(1, 8, 1))

    def forward(self, packed):
        if self.training:
            raise RuntimeError("The response service requires evaluation mode.")
        n = len(packed)
        bits = self.bit[packed.long()].flatten(2)
        h = (bits - self.mean) * self.inverse
        views = self.tower(torch.bmm(h.transpose(0, 1), self.stem).transpose(0, 1))
        joint = self.mixed(views.flatten(1))
        joint = joint + self.refine(joint)
        context, local = self.per_view(views + .4 * self.adapt(joint)[:, None, :]).chunk(2, -1)
        receptor = self.confidence * self.target + self.share * self.protein(self.rel)
        modulation, values = receptor.chunk(2, -1)
        base = self.shared(joint).reshape(n, 8, -1)
        weights = self.allocation(views)
        if self.channels:
            weights = weights + .7 * self.allocate(views) + .6 * self.gate(joint).reshape(n, 5, 8)
            mixture = torch.softmax(weights, 1).transpose(1, 2)
            specific = torch.bmm(mixture, local)
            gain = torch.tanh(self.gain(torch.bmm(mixture, context)))
            effect = (.5 * specific * gain) @ modulation.T
            logits = (base + self.mix * specific) @ values.T + self.vector * effect + self.bias
        else:
            evidence = (torch.softmax(weights, 1) * (local @ values.T)).sum(1)
            logits = base @ values.T + self.bias + self.mix * evidence[:, None]
        strength = self.potency(joint)
        common = logits[:, 2] + .36 * strength[:, 0, None]
        mu = common[:, None] + .72 * logits[:, 3:7] + .28 * strength[:, 1:, None]
        scale = .13 + 1.18 * torch.sigmoid(logits[:, 7:8] + self.width[None, :, None] - .61)
        return torch.cat([mu, scale], 1)
