"""Target-inductive molecule-protein scoring. No receptor ID embedding or lookup table."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class PairSpace(nn.Module):
    """Represent both partners and predict observation and conditional response separately.

    Every score for an additional protein is computed from its sequence/annotation tensor.
    No training-time recipient index is needed.
    """

    def __init__(
        self,
        chemical: int,
        receptor: int,
        hidden: int = 192,
        rank: int = 64,
        dropout: float = 0.15,
        activation: float = 0.8,
    ):
        super().__init__()
        self.chemical = chemical
        self.receptor = receptor
        self.rank = rank
        self.activation = activation

        def branch(n):
            return nn.Sequential(
                nn.Linear(n, hidden),
                nn.LayerNorm(hidden),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, rank * 2, bias=False),
            )

        self.molecule = branch(chemical)
        self.protein = branch(receptor)
        self.temperature = nn.Parameter(torch.tensor([2.8, 1.6]))
        self.bias = nn.Parameter(torch.zeros(()))

    def encode(self, x, module):
        return F.normalize(module(x).reshape(len(x), 2, self.rank), dim=-1)

    def scores(self, x, t):
        a = self.encode(x, self.molecule)
        b = self.encode(t, self.protein)
        tau = self.temperature.exp().clamp(1.0, 80.0)
        observed = tau[0] * (a[:, 0] @ b[:, 0].T)
        response = tau[1] * (a[:, 1] @ b[:, 1].T) + self.bias
        return observed, response

    def forward(self, x, t):
        observed, response = self.scores(x, t)
        return observed + self.activation * F.logsigmoid(response)

    def objective(
        self, x, t, index, y, correction, weight=None, conditional=1.0, positive=0.25
    ):
        """Full training-receptor competition. Weak records are measured, not absent."""
        observation, response = self.scores(x, t)
        row = torch.arange(len(x), device=x.device)
        measurement = F.cross_entropy(observation + correction, index, reduction="none")
        activity = F.binary_cross_entropy_with_logits(
            response[row, index], y, reduction="none"
        )
        loss = measurement + conditional * activity
        if positive:
            target = observation + self.activation * F.logsigmoid(response)
            loss = loss + positive * y * F.cross_entropy(
                target + correction, index, reduction="none"
            )
        return (
            loss.mean()
            if weight is None
            else torch.sum(loss * weight) / weight.sum().clamp_min(1e-8)
        )
