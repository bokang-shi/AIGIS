"""Inference-only implementation of the Phase XIX moleculeV response channel."""
from __future__ import annotations

import torch
from torch import nn


class MoleculeResponse(nn.Module):
    """Match the twelve development checkpoints without importing the training pipeline."""

    def __init__(self):
        super().__init__()
        targets, hidden, width, local = 2607, 448, 192, 64
        for name, shape in {
            "mean": (5, 2048),
            "inverse": (5, 2048),
            "bit": (256, 8),
            "rel": (targets, width),
            "confidence": (targets, 1),
            "share": (targets, 1),
            "source": (1, 1, targets),
        }.items():
            self.register_buffer(name, torch.empty(shape))
        self.stem = nn.Parameter(torch.empty(5, 2048, width))
        self.tower = nn.Sequential(
            nn.LayerNorm(width), nn.SiLU(), nn.Dropout(0.24),
            nn.Linear(width, width), nn.LayerNorm(width), nn.SiLU(),
        )
        self.mixed = nn.Sequential(
            nn.Linear(5 * width, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(0.22)
        )
        self.refine = nn.Sequential(
            nn.Linear(hidden, 2 * hidden), nn.GLU(), nn.LayerNorm(hidden),
            nn.SiLU(), nn.Dropout(0.22),
        )
        self.adapt = nn.Linear(hidden, width)
        self.shared = nn.Linear(hidden, 8 * local)
        self.per_view = nn.Sequential(nn.LayerNorm(width), nn.Dropout(0.16),
                                      nn.Linear(width, 2 * local))
        self.allocation = nn.Linear(width, 1)
        self.target = nn.Parameter(torch.empty(targets, 2 * local))
        self.protein = nn.Sequential(nn.Linear(width, 2 * local, bias=False))
        self.bias = nn.Parameter(torch.empty(1, 8, targets))
        self.mix = nn.Parameter(torch.empty(1, 8, 1))
        self.potency = nn.Linear(hidden, 5)
        self.width = nn.Parameter(torch.empty(4))

    def forward(self, packed):
        if self.training:
            raise RuntimeError("Load the signed weights and select evaluation mode.")
        bits = self.bit[packed.long()].flatten(2)
        h = (bits - self.mean) * self.inverse
        y = self.tower(torch.bmm(h.transpose(0, 1), self.stem).transpose(0, 1))
        merged = self.mixed(y.flatten(1))
        merged = merged + self.refine(merged)
        u = y + 0.4 * self.adapt(merged)[:, None, :]
        local = self.per_view(u).chunk(2, -1)[1]
        receptor = self.confidence * self.target + self.share * self.protein(self.rel)
        values = receptor.chunk(2, -1)[1]
        weights = torch.softmax(self.allocation(y), 1)
        evidence = (weights * (local @ values.T)).sum(1)
        shared = self.shared(merged).reshape(len(h), 8, -1)[:, 2] @ values.T
        return (shared + self.bias[:, 2] + self.mix[:, 2] * evidence
                + 0.36 * self.potency(merged)[:, 0, None])
