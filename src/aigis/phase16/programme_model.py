"""Inductive pharmacological response and co-observation scores on separate heads.

The input fingerprint channels are five packed bit vectors. The receptor
coordinates are similarity profiles against a fixed donor catalogue. No
compound identifiers or query-programme labels are input to the model.
"""

import torch
import torch.nn.functional as F
from torch import nn


class ProgrammeModel(nn.Module):
    def __init__(self, donors, width=128, rank=48, dropout=0.22):
        super().__init__()
        self.register_buffer(
            "lookup",
            ((torch.arange(256)[:, None] >> torch.arange(8)) & 1).to(torch.uint8),
        )
        self.molecular = nn.Sequential(
            nn.Linear(10240, width),
            nn.LayerNorm(width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
            nn.LayerNorm(width),
            nn.GELU(),
        )
        self.response = nn.Linear(width, rank, bias=False)
        self.coverage = nn.Linear(width, rank, bias=False)
        self.general = nn.Linear(width, 1)
        self.protein = nn.Sequential(
            nn.Linear(donors, width),
            nn.LayerNorm(width),
            nn.GELU(),
            nn.Dropout(dropout / 2.0),
        )
        self.receiver = nn.Linear(width, rank, bias=False)
        self.programme = nn.Linear(width, rank, bias=False)
        self.baseline = nn.Linear(width, 1)
        self.gain = rank**-0.5

    def encode(self, packed):
        # Bit order is immaterial if applied identically to catalogue and query.
        if (
            packed.ndim != 3
            or packed.shape[1:] != (5, 256)
            or packed.dtype != torch.uint8
        ):
            raise ValueError("Expected [N,5,256] packed bytes.")
        x = self.lookup[packed.long()].reshape(len(packed), 5, 2048).float()
        x = 32.0 * F.normalize(x, dim=-1)
        return self.molecular(x.flatten(1))

    def forward(self, packed, coordinates):
        x = self.encode(packed)
        u = self.protein(coordinates)
        # Protein and molecule contributions are retained separately.
        interaction = self.gain * (self.response(x) * self.receiver(u)).sum(-1)
        visibility = self.gain * (self.coverage(x) * self.programme(u)).sum(-1)
        return torch.stack(
            (
                interaction,
                self.general(x).squeeze(-1),
                self.baseline(u).squeeze(-1),
                visibility,
            ),
            dim=-1,
        )


def disjoint_loss(
    net,
    packed,
    coordinates,
    ligand,
    receptor,
    label,
    offset,
    weight,
    positive,
    negative,
    decoy,
    record_weight,
    *,
    adjusted=True,
    pair_weight=0.30,
    observation_weight=0.35,
):
    """One minibatch of measured labels, paired contrasts and record matching.

    The first term uses measured records only. The second term compares
    active and weak measurements of the same receptor in the same programme.
    The third is conditional record matching, without labelling a reassigned
    pair as an inactive measurement.
    """
    code = net.encode(packed[ligand])
    protein = net.protein(coordinates)
    x = net.response(code)
    p = net.receiver(protein)
    response = net.gain * (x * p[receptor]).sum(-1)
    response = response + net.general(code).squeeze(-1)
    if adjusted:
        response = response + offset
    else:
        response = response + net.baseline(protein).squeeze(-1)[receptor]
    obs = F.binary_cross_entropy_with_logits(response, label, reduction="none")
    loss = (obs * weight).sum() / weight.sum().clamp_min(1.0)
    if pair_weight:
        # positive/negative are two-column tables [ligand, receptor].
        xp = net.encode(packed[positive[:, 0]])
        xn = net.encode(packed[negative[:, 0]])
        d = xp - xn
        change = net.gain * (net.response(d) * p[positive[:, 1]]).sum(-1)
        change = change + net.general(xp).squeeze(-1) - net.general(xn).squeeze(-1)
        loss = loss + pair_weight * F.softplus(-change).mean()
    if observation_weight:
        g, h = net.coverage(code), net.programme(protein)
        margin = net.gain * (g * (h[receptor] - h[decoy])).sum(-1)
        contrast = (
            record_weight * F.softplus(-margin)
        ).sum() / record_weight.sum().clamp_min(1.0)
        loss = loss + observation_weight * contrast
    return loss
