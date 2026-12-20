"""Response-conditioned routing of covariance influence scores."""

from __future__ import annotations

import torch
from torch import nn


class InfluenceGate(nn.Module):
    """A candidate-specific correction with rank-one chemical/protein gates.

    Each entry of field is the change in the prediction if a specified
    ligand and protein view replace a small amount of prior evidence. The
    routing features use only the magnitude of these derivatives plus the
    current candidate score.
    """

    def __init__(self, rows, cols, experts=8, width=16, variant="pair"):
        super().__init__()
        if variant not in ("pair", "static", "additive", "direct"):
            raise ValueError("Unknown architecture")
        self.variant = variant
        self.left = nn.Parameter(torch.randn(rows, experts) * 0.22)
        self.right = nn.Parameter(torch.randn(cols, experts) * 0.22)
        self.route = nn.Sequential(
            nn.Linear(rows + cols + 2, width),
            nn.SiLU(),
            nn.Linear(width, experts),
            nn.Tanh(),
        )
        self.bias = nn.Linear(rows * cols, 1, bias=False)
        nn.init.zeros_(self.bias.weight)
        self.expert = nn.Parameter(torch.zeros(experts))

    def forward(self, field, score):
        flat = field.flatten(1)
        shared = self.bias(flat).flatten()
        if self.variant == "static":
            return shared
        support = torch.cat(
            (
                field.abs().mean(1),
                field.abs().mean(2),
                score[:, None],
                score.abs()[:, None],
            ),
            1,
        )
        gate = self.route(support)
        a = self.left[:, None, :]
        b = self.right[None, :, :]
        crossing = a * b if self.variant != "additive" else (a + b) * 0.17
        terms = flat @ crossing.flatten(0, 1)
        out = (
            self.expert
            * gate
            * (torch.tanh(terms) if self.variant == "pair" else terms)
        ).sum(1)
        return shared + out
