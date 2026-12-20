"""The four catalogue experts. Train the two parents, then their two set-loss descendants.

Use a training-only binary CSR matrix of size molecules by catalogue, and
the corresponding uint8 five-view fingerprints in identical row order.
Angles in the packed representation are decoded least-significant bit first.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import ceil, sqrt

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Config:
    mid: int
    skip: bool
    drop: float
    bit_drop: float
    view_drop: float
    inv: float
    margin: float
    reciprocal: float
    degree: float
    batch: int
    peak: float
    epochs: int
    seed: int
    parent: str | None = None
    auxiliary: bool = False


RECIPES = {
    "base": Config(
        640, True, 0.31, 0.045, 0.18, 0.07, 0.61, 0.23, 0.12, 1536, 0.0023, 25, 7153
    ),
    "refwide": Config(
        768, False, 0.35, 0.055, 0.0, 0.0, 0.0, 0.0, 0.21, 1536, 0.0025, 23, 7105
    ),
    "set": Config(
        640, True, 0.31, 0.045, 0.18, 0.041, 0.58, 0.08, 0.61, 896, 0.00072, 7, 16101, "base"
    ),
    "wide": Config(
        768, False, 0.35, 0.045, 0.08, 0.02, 0.58, 0.08, 0.80, 896, 0.00072, 7, 16101, "refwide"
    ),
}


def recipe(key, auxiliary=False):
    """The original nested development curriculum uses a distinct parent schedule."""
    p = RECIPES[key]
    if auxiliary and p.parent is None:
        return replace(p, batch=1408, bit_drop=0.065 if p.skip else 0.055, auxiliary=True)
    return p


class Expert(nn.Module):
    def __init__(self, cfg, targets):
        super().__init__()
        self.cfg = cfg
        d = cfg.mid
        self.stem = nn.Sequential(
            nn.Linear(10240, 2048, bias=False),
            nn.BatchNorm1d(2048),
            nn.SiLU(),
            nn.Dropout(cfg.drop),
            nn.Linear(2048, d, bias=False),
            nn.BatchNorm1d(d),
            nn.SiLU(),
            nn.Dropout(0.75 * cfg.drop),
        )
        if cfg.skip:
            self.shortcut = nn.Sequential(
                nn.Linear(d, d, bias=False),
                nn.BatchNorm1d(d),
                nn.SiLU(),
                nn.Dropout(0.65 * cfg.drop),
                nn.Linear(d, d, bias=False),
                nn.BatchNorm1d(d),
            )
        self.head = nn.Linear(d, targets)

    def forward(self, packed):
        if packed.ndim != 3 or packed.shape[1:] != (5, 256) or packed.dtype != torch.uint8:
            raise ValueError("Use packed uint8 fingerprints [batch,5,256].")
        shift = torch.arange(8, dtype=torch.uint8, device=packed.device)
        b = ((packed[..., None] >> shift) & 1).flatten(-2).float()
        z = F.normalize(b, dim=2) * (32 / sqrt(5))
        if self.training:
            z = F.dropout(z, self.cfg.bit_drop)
            if self.cfg.view_drop:
                u = torch.rand((len(z), 5, 1), device=packed.device)
                keep = (
                    u >= self.cfg.view_drop
                    if not self.cfg.parent and not self.cfg.auxiliary
                    else u > self.cfg.view_drop
                )
                keep[:, 0] = True
                z = F.normalize((z * keep).flatten(1), dim=1) * 32.0
        h = self.stem(z.flatten(1))
        if self.cfg.skip:
            h = h + 0.4 * self.shortcut(h)
        return self.head(h).float()


def restore(key, state, *, auxiliary=False, device="cpu"):
    weights = state.get("weights", state)
    model = Expert(recipe(key, auxiliary), weights["head.weight"].shape[0])
    model.load_state_dict(weights, strict=True)
    return model.eval().to(device)


def target_weights(p, count):
    if p.parent is None and not p.auxiliary:
        s = (count + 8.0) ** (-p.inv)
        return s / (s * count).sum() * count.sum()
    s = (count + 6.0) ** (-p.inv)
    return s / ((s * count).sum() / count.sum())


def criterion(z, p, i, j, degree, weight):
    """Observed association retrieval only. Other positives do not compete in the set heads."""
    if p.parent is not None:
        pos = z[i, j]
        masked = z.clone()
        masked[i, j] = -1.0e4
        loss = F.softplus(masked.logsumexp(1)[i] - pos + p.margin)
        loss = loss + p.reciprocal * (z.logsumexp(0)[j] - pos)
        mass = degree[i].float() ** (p.degree - 1.0) * weight[j]
        return (mass * loss).sum() / len(z)
    shifted = z.clone()
    shifted[i, j] -= p.margin
    loss = -F.log_softmax(shifted, 1)[i, j]
    fraction = (1.0 - p.degree) / degree[i] + p.degree
    if p.auxiliary:
        if p.reciprocal:
            loss = loss - p.reciprocal * F.log_softmax(z, 0)[i, j]
        return (loss * weight[j] * fraction).sum() / len(z)
    mass = fraction * weight[j]
    main = (mass * loss).sum() / len(z)
    if p.reciprocal:
        retrieval = (-mass * F.log_softmax(z, 0)[i, j]).sum() / len(z)
        main = main + p.reciprocal * retrieval
    return main


def fit(key, packed, y, *, parent=None, auxiliary=False, device="cpu", progress=None):
    """Reproduce the training schedule; progress(epoch, loss, model) may persist checkpoints.

    For set and wide, pass the corresponding fitted parent state dictionary.
    The complete fingerprint bank stays on device. Use CUDA with native BF16
    for the original autocast path, otherwise this implementation uses FP32.
    """
    p = recipe(key, auxiliary)
    n, targets = y.shape
    if (p.parent is None) != (parent is None):
        raise ValueError(f"{key} requires parent {p.parent!r}.")
    if (
        y.format != "csr"
        or not y.has_canonical_format
        or not (y.data == 1).all()
        or (np.diff(y.indptr) == 0).any()
        or packed.shape != (n, 5, 256)
        or n < 2
    ):
        raise ValueError(
            "Align a binary CSR with at least one record per donor and the input rows."
        )
    dev = torch.device(device)
    fast = dev.type == "cuda"
    if fast and not torch.cuda.is_bf16_supported():
        raise ValueError("The requested CUDA training recipe requires native BF16.")
    torch.manual_seed(p.seed)
    obj = Expert(p, targets)
    if parent is not None:
        obj.load_state_dict(parent.get("weights", parent), strict=True)
    obj.to(dev)
    x = torch.as_tensor(packed, device=dev)
    count = torch.as_tensor(np.asarray(y.sum(0)).ravel(), device=dev, dtype=torch.float32)
    weight = target_weights(p, count)
    off = torch.as_tensor(y.indptr, device=dev, dtype=torch.long)
    col = torch.as_tensor(y.indices, device=dev, dtype=torch.long)
    steps = ceil(n / p.batch)
    alternate = p.parent is not None or p.auxiliary
    opt = torch.optim.AdamW(
        obj.parameters(), lr=p.peak, weight_decay=0.023 if alternate else 0.025, fused=fast
    )
    settings = (
        {
            "pct_start": 0.10,
            "div_factor": 8.0,
            "final_div_factor": 14.0,
            "cycle_momentum": False,
        }
        if alternate
        else {"pct_start": 0.12, "final_div_factor": 12.0}
    )
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        p.peak,
        epochs=p.epochs,
        steps_per_epoch=steps,
        **settings,
    )
    for epoch in range(1, p.epochs + 1):
        obj.train()
        total = torch.zeros((), device=dev)
        for batch in torch.tensor_split(torch.randperm(n, device=dev), steps):
            opt.zero_grad(set_to_none=True)
            start = off[batch]
            d = off[batch + 1] - start
            i = torch.repeat_interleave(d)
            j = col[torch.arange(len(i), device=dev) + (start - d.cumsum(0) + d)[i]]
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=fast):
                z = obj(x[batch])
            loss = criterion(z, p, i, j, d, weight)
            loss.backward()
            if alternate:
                nn.utils.clip_grad_norm_(obj.parameters(), 4.0)
            opt.step()
            schedule.step()
            total += loss.detach()
        if not torch.isfinite(total):
            raise FloatingPointError("Non-finite training objective.")
        if progress is not None:
            progress(epoch, float(total) / steps, obj)
    return obj.eval()
