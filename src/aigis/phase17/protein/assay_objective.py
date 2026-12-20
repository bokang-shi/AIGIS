"""Query-conditioned coefficients for transferring measured response."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

STATIC = (
    "exposure_field",
    "response_field",
    "exposure_link",
    "response_link",
    "launch",
)


def standardise(data, mean, sd):
    """Rescale features using frozen training statistics and retain the original additive score."""
    if (
        mean.shape != sd.shape
        or mean.ndim != 1
        or data.shape[-1] != len(mean)
        or torch.any(sd <= 0)
    ):
        raise ValueError("Use one positive fitted scale per feature.")
    score = (
        data[..., 0] + 0.30 * data[..., 1] + data[..., 2] + data[..., 3] + data[..., 4]
    )
    return ((data - mean) / sd).clamp(-5.0, 5.0), score


def channels(names, kind):
    if tuple(names[:5]) != STATIC or len(set(names)) != len(names):
        raise ValueError("Use the shared five features first and unique names.")
    if kind not in {
        "base",
        "proximity",
        "moments",
        "fixed",
        "shuffled",
        "full",
        "linear",
    }:
        raise ValueError(f"Unknown response treatment {kind!r}.")
    common = ["exposure_field", "exposure_link", "launch"]
    conditional = ["response_field", "response_link"]
    if kind != "base":
        common += ["similarity", "exposure", "heterogeneity"]
    if kind not in ("base", "proximity"):
        common += ["rate", "deviation"]
    if kind in ("full", "shuffled", "linear", "fixed"):
        prefix = "shuffle_" if kind == "shuffled" else ""
        for channel in ("activity", "potency"):
            conditional.append(prefix + channel + "_fixed")
            if kind != "fixed":
                conditional.append(prefix + channel)
                common.append(prefix + channel + "_size")
    return [names.index(k) for k in common], [names.index(k) for k in conditional]


class ConditionalStudy(nn.Module):
    """Split a shared additive score into an exposure term and a signed response term."""

    def __init__(self, names, mode, width=18):
        super().__init__()
        self.mode = mode
        self.common, self.response = channels(tuple(names), mode)
        self.exposure = nn.Sequential(
            nn.Linear(len(self.common), width),
            nn.SiLU(),
            nn.Dropout(0.18),
            nn.Linear(width, 1 + len(self.response)),
        )
        self.common_coef = nn.Parameter(torch.zeros(len(self.common)))
        self.response_coef = nn.Parameter(torch.zeros(len(self.response)))
        self.temperature = nn.Parameter(torch.tensor(-0.35))
        nn.init.zeros_(self.exposure[-1].bias)
        nn.init.zeros_(self.exposure[-1].weight)

    def forward(self, x, base=None):
        exposure = x[..., self.common]
        response = x[..., self.response]
        delta = self.exposure(exposure)
        gamma = self.response_coef
        if self.mode != "linear":
            gamma = gamma + 0.8 * torch.tanh(delta[..., 1:])
        marginal = exposure @ self.common_coef + delta[..., 0]
        relative = (gamma * response).sum(-1)
        if base is not None:
            marginal = marginal + F.softplus(self.temperature) * base
        return marginal + relative, marginal, relative

    def objective(self, x, base, rank_rows, pair_weight=1.0):
        """Rank a recorded active first among 32, with optional active/weak matched pairs."""
        if (
            x.ndim != 2
            or rank_rows < 32
            or rank_rows % 32
            or rank_rows > len(x)
            or (len(x) - rank_rows) % 2
            or pair_weight < 0
            or base.shape != (len(x),)
        ):
            raise ValueError("Expected 32-way rank groups followed by ordered pairs.")
        pred = self(x, base)[0]
        rank = pred[:rank_rows].reshape(-1, 32)
        pair = pred[rank_rows:].reshape(-1, 2)
        loss = F.cross_entropy(
            rank, torch.zeros(len(rank), dtype=torch.long, device=rank.device)
        )
        if len(pair):
            loss = loss + pair_weight * F.softplus(pair[:, 1] - pair[:, 0]).mean()
        return loss + 0.005 * pred.square().mean()
