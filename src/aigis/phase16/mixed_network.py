"""The two five-fingerprint molecular classifiers and their set-valued fit.

Torch is needed only for the molecular networks. Each expert starts from a
compatible, caller-supplied checkpoint. Both receive five 2048-bit fingerprints,
one bit vector per view and 256 packed bytes per view. The integer target axis
must match the supplied training labels and the pretrained output layer.
"""

from __future__ import annotations

from math import ceil, sqrt

import torch
from torch import nn
from torch.nn import functional as F

from .mixed_catalogue import VIEWS, WIDE, noncompeting_loss, target_weights


class FingerprintExpert(nn.Module):
    def __init__(self, target_count: int, name: str):
        super().__init__()
        if name not in ("views", "wide"):
            raise ValueError("Choose views or wide")
        self.name = name
        self.spec = VIEWS if name == "views" else WIDE
        self.view_dropout = 0.18 if name == "views" else 0.08
        d = 640 if name == "views" else 768
        drop = 0.31 if name == "views" else 0.35
        self.stem = nn.Sequential(
            nn.Linear(10240, 2048, bias=False),
            nn.BatchNorm1d(2048),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(2048, d, bias=False),
            nn.BatchNorm1d(d),
            nn.SiLU(),
            nn.Dropout(0.75 * drop),
        )
        if name == "views":
            self.shortcut = nn.Sequential(
                nn.Linear(d, d, bias=False),
                nn.BatchNorm1d(d),
                nn.SiLU(),
                nn.Dropout(0.65 * drop),
                nn.Linear(d, d, bias=False),
                nn.BatchNorm1d(d),
            )
        self.head = nn.Linear(d, target_count)

    def latent(self, x):
        if x.dtype != torch.uint8 or x.ndim != 3 or tuple(x.shape[1:]) != (5, 256):
            raise ValueError("Expected [molecules, 5, 256] packed fingerprint bytes")
        shift = torch.arange(8, device=x.device, dtype=torch.uint8)
        bits = ((x[..., None] >> shift) & 1).flatten(-2).float()
        views = F.normalize(bits, dim=2) * (32.0 / sqrt(5.0))
        if self.training:
            views = F.dropout(views, 0.045)
            keep = torch.rand(len(x), 5, 1, device=x.device) > self.view_dropout
            keep[:, 0] = True
            views = F.normalize((views * keep).flatten(1), dim=1) * 32.0
        h = self.stem(views.flatten(1))
        if self.name == "views":
            h = h + 0.4 * self.shortcut(h)
        return h

    def forward(self, packed):
        return self.head(self.latent(packed)).float()


def adapt(
    expert: FingerprintExpert, packed, offsets, targets, *, epochs=7, batch_size=896
):
    """Update a loaded classifier in place, using sparse positive labels only.

    Packed, offsets and targets are tensors on the same device as the expert.
    The last two arguments use the CSR row-offset and column-index convention.
    Each molecule must have at least one distinct recorded target. Set the
    random seed and load the initial state dict before calling this routine.
    """
    n = len(packed)
    if n < 2 or len(offsets) != n + 1 or torch.any(offsets[1:] <= offsets[:-1]):
        raise ValueError(
            "Require at least two labelled rows and a valid CSR offset axis"
        )
    if int(offsets[0]) != 0 or int(offsets[-1]) != len(targets):
        raise ValueError("CSR bounds must match the label count")
    device = packed.device
    offsets = offsets.long()
    targets = targets.long()
    count = torch.bincount(targets, minlength=expert.head.out_features).float()
    if len(count) != expert.head.out_features:
        raise ValueError("Target label exceeds output width")
    weights = target_weights(count, expert.spec)
    steps = ceil(n / batch_size)
    if n // steps < 2:
        raise ValueError("Batch normalisation requires at least two examples")
    use_cuda = device.type == "cuda"
    optimizer = torch.optim.AdamW(
        expert.parameters(), lr=0.00072, weight_decay=0.023, fused=use_cuda
    )
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        0.00072,
        epochs=epochs,
        steps_per_epoch=steps,
        pct_start=0.10,
        div_factor=8.0,
        final_div_factor=14.0,
        cycle_momentum=False,
    )
    losses = []
    for _ in range(epochs):
        expert.train()
        total = torch.zeros((), device=device)
        for ids in torch.tensor_split(torch.randperm(n, device=device), steps):
            start = offsets[ids]
            degree = offsets[ids + 1] - start
            rows = torch.repeat_interleave(degree)
            positions = torch.arange(len(rows), device=device)
            labels = targets[positions + (start - degree.cumsum(0) + degree)[rows]]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_cuda):
                values = expert(packed[ids])
            loss = noncompeting_loss(values, rows, labels, degree, weights, expert.spec)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(expert.parameters(), 4.0)
            optimizer.step()
            schedule.step()
            total += loss.detach()
        losses.append(float(total) / steps)
    expert.eval()
    return losses
