"""Independent target-level control for the same ligand statistics."""

import torch
from torch import nn


class Pointwise(nn.Module):
    """No target-to-target messages or latent combinations.

    A shared head reads the 28 descriptors for each candidate and its own
    chemical-vote logit. All operations preserve the separate target axis.
    """

    def __init__(self, features=28):
        super().__init__()
        self.incoming = nn.Sequential(
            nn.Linear(features, 192), nn.LayerNorm(192), nn.SiLU()
        )
        self.mapping = nn.Sequential(
            nn.Linear(192, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Dropout(0.13),
            nn.Linear(192, 192),
            nn.LayerNorm(192),
        )
        self.out = nn.Sequential(
            nn.SiLU(), nn.Linear(192, 64), nn.SiLU(), nn.Dropout(0.13), nn.Linear(64, 1)
        )

    def forward(
        self, x, prior, metadata=None, available=None, positive=None, weak=None
    ):
        h = self.incoming(x)
        value = self.out(h + self.mapping(h)) + 0.68 * prior[:, :, None]
        return value, torch.zeros((len(x), 1), dtype=value.dtype, device=value.device)
