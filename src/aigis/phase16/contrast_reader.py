"""Learn target-conditioned chemistry weighting over signed ligand contrasts."""

import torch
from torch import nn


class Reader(nn.Module):
    """Read a fixed-length donor list. Weight depends only on unsigned features.

    Last dimension comprises six chemical similarities, five differences in
    mean target similarity, their five midpoints, and log effective support.
    Swapping every positive and negative group reverses the score exactly.
    """

    def __init__(self, mode="conditional", hidden=16):
        super().__init__()
        self.mode = mode
        self.map = nn.Sequential(nn.Linear(11, hidden), nn.Tanh(), nn.Linear(hidden, 6))
        self.read = nn.Sequential(
            nn.Linear(17, hidden), nn.SiLU(), nn.Linear(hidden, 6)
        )
        self.register_buffer(
            "chem_offset", torch.log(torch.tensor([0.45, 0.08, 0.08, 0.17, 0.14, 0.08]))
        )
        self.register_buffer(
            "target_offset", torch.log(torch.tensor([0.22, 0.40, 0.08, 0.15, 0.15]))
        )
        for layer in (self.map[-1], self.read[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, inputs):
        m = inputs[..., :6]
        d = inputs[..., 6:11]
        h = inputs[..., 11:]
        if self.mode == "prior":
            m = torch.zeros_like(m)
        support = torch.cat([d.abs(), h], dim=2)
        if self.mode == "common":
            support = torch.zeros_like(support)
        logits = self.chem_offset + 1.6 * self.map(support).tanh()
        chemistry = (m * logits.softmax(2)).sum(2)
        if self.mode == "separable":
            chemistry = (m * self.chem_offset.softmax(0)).sum(2)
        if self.mode in ("common", "separable"):
            m = torch.zeros_like(m)
        signals = self.read(torch.cat([m, support], dim=2)).tanh()
        score = chemistry + 0.28 * h[..., :5].mean(2) + 2.5 * signals[..., 0]
        target = self.target_offset + 2.2 * signals[..., 1:]
        raw = (d * target.softmax(2)).sum(2)
        return (raw * score.softmax(1)).sum(1)
