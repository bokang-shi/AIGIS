"""Learn a distribution over evidence donors for recipients with no direct support."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class DonorField(nn.Module):
    """A shared relationship function with no receptor-indexed fit parameters.

    Each row of relations is a new recipient with k proposed historical donors.
    A separate concentration controls attenuation when all links are poor.
    """

    def __init__(self, features: int, width: int = 24, base: float = 1.0):
        super().__init__()
        self.smooth = nn.Sequential(
            nn.Linear(features, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, 3),
        )
        self.base = base
        self.prior = nn.Parameter(torch.zeros(3))
        self.correction = nn.Parameter(torch.zeros(features))
        self.shift = nn.Parameter(torch.zeros(features))
        self.logscale = nn.Parameter(torch.tensor(3.4))

    def forward(self, relations, initial, valid):
        """Return mixture weights, exposure confidence and a chemical response gate."""
        logits = self.smooth(relations)
        score = self.base * initial + logits[..., 0] + relations @ self.correction
        score = score.masked_fill(~valid, -1.0e4)
        alpha = F.softmax(score, dim=1) * valid
        alpha = alpha / alpha.sum(1, keepdim=True).clamp_min(1e-7)
        adj = (alpha * (logits[..., 1] + relations @ self.shift)).sum(1)
        confidence = 1 + 0.76 * torch.tanh(self.prior[0] + adj)
        response = 0.75 * torch.tanh(self.prior[1] + (alpha * logits[..., 2]).sum(1))
        return alpha, confidence, response

    def prototypes(self, relations, initial, valid, observed, conditional):
        w, g, r = self(relations, initial, valid)
        visible = torch.bmm(w.unsqueeze(1), observed).squeeze(1)
        active = torch.bmm(w.unsqueeze(1), conditional).squeeze(1)
        return (
            (visible + r[:, None] * active)
            * g[:, None]
            * self.logscale.clamp(0.0, 6.0).exp()
        )

    def objective(self, compound, receptors, chosen, active, weight):
        score = compound @ receptors.T
        loss = F.cross_entropy(score, chosen, reduction="none")
        w = weight * (0.52 + 0.48 * active)
        return (loss * w).sum() / w.sum().clamp_min(1e-7)
