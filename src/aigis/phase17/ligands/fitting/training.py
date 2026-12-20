"""Train the selected conditional target profile on held molecular proposals."""

from __future__ import annotations

from dataclasses import fields
from math import ceil, isfinite

import numpy as np
import torch

from ..added17 import WIDTH
from ..enriched17 import EnrichedProfiles
from ..profile_kernel17 import loss
from ..query17 import batches, member


def configuration(measured):
    evidence = "united" if measured else "historical"
    return {
        "name": "ridge-" + evidence + "-conditional",
        "gate": "ridge",
        "evidence": evidence,
        "objective": "conditional",
        "epochs": 16,
        "batch": 128,
        "peak": 0.0023,
        "weight_decay": 0.031,
        "seed": 17929,
        "warm": 0.16,
        "clip": 3.0,
        "heads": 8,
        "width": 96,
        "drop": 0.13,
    }


def slice_rows(packet, indices):
    """Read a slice of either profile dataclass. Use a custom reader for disk shards."""
    if packet is None:
        return None
    values = {}
    for f in fields(packet):
        item = getattr(packet, f.name)
        if item is None or np.isscalar(item):
            values[f.name] = item
        else:
            values[f.name] = item[indices]
    return type(packet)(**values)


def memory_reader(panel, observations=None):
    def read(rows):
        return slice_rows(panel, rows), slice_rows(observations, rows)

    return read


def fit_scale(x, train):
    selected = np.random.default_rng(1768).choice(
        train, size=min(1024, len(train)), replace=False
    )
    data = np.asarray(x[selected], dtype="f").reshape(-1, 88)
    scale = np.maximum(np.quantile(np.abs(data), 0.8, axis=0).astype("f"), 1.0e-5)
    transformed = np.arcsinh(data / scale)
    return np.stack([scale, transformed.mean(0), transformed.std(0).clip(0.065)])


def fit_fold(fetch, x, y, folds, held, *, measured, device="cpu", recipe=None):
    """Fit one member using all rows outside the designated fold.

    fetch(rows) must return a MoleculePanel and optional Responses for those
    rows, in order. Every profile is fitted on the original 64 nominees. x
    is the matching 88-column tensor or memory map. y is [n,64] recorded
    membership, never a matrix recoding unobserved assays as weak measurements.
    Supply the four groups externally, holding chemical series together.
    """
    device = torch.device(device)
    cuda = device.type == "cuda"
    cfg = configuration(measured) if recipe is None else dict(recipe)
    if cfg["evidence"] != configuration(measured)["evidence"]:
        raise ValueError("The recipe must use the chosen evidence bank.")
    folds = np.asarray(folds)
    y = np.asarray(y, dtype="f")
    if not (
        folds.shape == (len(y),) and set(np.unique(folds)) == set(range(4)) and held in range(4)
    ):
        raise ValueError("Expected four grouped folds.")
    if x.shape != (len(y), 64, 88) or y.shape != (len(y), 64) or np.any((y != 0) & (y != 1)):
        raise ValueError("Expected 88 features and binary membership on each of 64 candidates.")
    train = np.flatnonzero(folds != held)
    torch.manual_seed(cfg["seed"] + held)
    net = EnrichedProfiles(
        WIDTH[cfg["evidence"]],
        width=cfg["width"],
        states=cfg["heads"],
        drop=cfg["drop"],
    ).to(device)
    norm = torch.as_tensor(fit_scale(x, train), device=device)
    opt = torch.optim.AdamW(
        net.parameters(),
        lr=cfg["peak"],
        weight_decay=cfg["weight_decay"],
        fused=cuda,
    )
    steps = ceil(len(train) / cfg["batch"])
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        cfg["peak"],
        epochs=cfg["epochs"],
        steps_per_epoch=steps,
        pct_start=cfg["warm"],
        div_factor=6.0,
        final_div_factor=10.0,
        cycle_momentum=False,
    )
    history = []
    for _ in range(cfg["epochs"]):
        net.train()
        running = torch.zeros((), device=device)
        order = torch.randperm(len(train), device=device)
        for part in torch.tensor_split(order, steps):
            idx = train[part.cpu().numpy()]
            packet, auxiliary = fetch(idx)
            raw = batches(packet, norm, cfg["evidence"], auxiliary)
            target = torch.as_tensor(y[idx], device=device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cuda):
                states, mixture = net(*raw)
            observed = torch.rand_like(target) < 0.5
            objective = loss(target, states, mixture, observed, cfg["objective"])
            objective.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), cfg["clip"])
            opt.step()
            schedule.step()
            running += objective.detach()
        history.append(float(running) / steps)
        if not isfinite(history[-1]):
            raise FloatingPointError("Profile training diverged.")
    return {
        "config": cfg,
        "fold": int(held),
        "norm": norm.detach().cpu(),
        "state": {k: v.detach().cpu() for k, v in net.state_dict().items()},
        "learning": history,
    }


def fit_profiles(fetch, x, membership, folds, *, measured, device="cpu", recipe=None):
    """Yield one CPU state at a time so callers can save each fitted fold."""
    for k in range(4):
        yield fit_fold(
            fetch, x, membership, folds, k, measured=measured, device=device, recipe=recipe
        )


def load_profiles(payloads, *, measured, device="cpu"):
    ordered = sorted(payloads, key=lambda p: p["fold"])
    if [int(p["fold"]) for p in ordered] != list(range(4)):
        raise ValueError("Expected one state per fold.")
    if any(p["config"] != configuration(measured) for p in ordered):
        raise ValueError("The fitted states do not match this profile specification.")
    return [member(p, device) for p in ordered]
