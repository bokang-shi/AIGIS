"""A learned readout of assay association after reassigning ligands to receptors.

Inputs are training-only, per-outcome neighbourhood moments. Ordinary activity
prevalence affects the marginals, while the interaction field compares actual
co-occurrence with the exact expectation under independent re-pairing.
"""

from __future__ import annotations

import torch
from torch import nn

from .moments import interaction_features, neighbourhood_moments

__all__ = ["InteractionField", "interaction_features", "neighbourhood_moments"]


class InteractionField(nn.Module):
    """Candidate-specific latent interactions plus an optional existing score.

    A learned molecule kernel and receptor kernel filter each response channel
    jointly. A separate learned interaction measures the product of the two
    marginal responses. The two contrasts may change in opposite directions.
    Prediction uses only one query's fields. There is no batch normalisation.
    """

    def __init__(self, context, bands=8, width=20, drop=0.2, variant="both"):
        super().__init__()
        self.variant = variant
        if variant not in (
            "both",
            "independent",
            "copula",
            "plain",
            "prior",
            "field",
            "nopair",
            "support",
            "difference",
            "paironly",
            "separate",
        ):
            raise ValueError(variant)
        self.a = nn.Linear(2 * bands, width)
        self.b = nn.Linear(2 * bands, width)
        self.match = nn.Linear(2 * bands * bands, width, bias=False)
        self.anchor = nn.Linear(context, width)
        self.detector = nn.Linear(4 * width, 2 * width)
        self.out = nn.Sequential(nn.SiLU(), nn.Dropout(drop), nn.Linear(2 * width, 1))
        self.lead = nn.Linear(4 * width, 1, bias=False)
        self.gate = nn.Linear(3 * width, width)
        self.dropout = nn.Dropout(drop)
        self.a_filter = nn.Parameter(torch.empty(2, bands, width))
        self.b_filter = nn.Parameter(torch.empty(2, bands, width))
        nn.init.normal_(self.a_filter, std=0.3)
        nn.init.normal_(self.b_filter, std=0.3)
        nn.init.normal_(self.out[-1].weight, std=0.05)
        nn.init.normal_(self.lead.weight, std=0.03)

    def forward(self, ligand, receptor, interaction, context):
        """Inputs have 2 channels for response differential and mean support."""
        h = self.anchor(context)
        a = self.a(ligand.flatten(1))
        b = self.b(receptor.flatten(1))
        if self.variant in (
            "field",
            "plain",
            "nopair",
            "support",
            "difference",
            "paironly",
            "separate",
        ):
            h = torch.zeros_like(h)
        if self.variant in ("prior", "copula", "paironly"):
            a = torch.zeros_like(a)
            b = torch.zeros_like(b)
        if self.variant in ("independent", "prior", "nopair", "separate"):
            c = torch.zeros_like(a)
        else:
            if self.variant in ("support", "difference"):
                mask = interaction.new_tensor(
                    [0.0, 1.0] if self.variant == "support" else [1.0, 0.0]
                )
                interaction = interaction * mask[None, :, None, None]
            filt = self.a_filter[:, :, None, :] * self.b_filter[:, None, :, :]
            e = interaction.flatten(1) @ filt.flatten(0, 2)
            c = 0.5 * (self.match(interaction.flatten(1)) + e)
        x = torch.cat((a, b, h), dim=1)
        attention = torch.sigmoid(self.gate(x))
        z = torch.cat((x, 2.0 * attention * c), dim=1)
        cross = torch.cat((a * b, c * (a + b), h * c, h * (a - b)), dim=1)
        if self.variant == "separate":
            return self.lead(z).flatten()
        nonlinear = self.detector(self.dropout(z + 0.25 * cross))
        return (self.out(nonlinear) + self.lead(z)).flatten()
