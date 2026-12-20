"""Fit the six retained Broad molecular heads using their original update equations."""

from __future__ import annotations

import math

import numpy as np
import torch
from torch.nn import functional as F

from ._inputs import BROAD_TARGETS, folder, read
from ._state import finish, partial, progress_state, resume_state


def configuration(name):
    base = dict(
        variant=name,
        width=1280,
        mid=512,
        drop=0.38,
        feature=5,
        bs=1536,
        loss="mass",
        fraction=0.21,
        dual=False,
        epochs=18,
        scale=True,
        powers=0.0,
        lr=0.003,
        decay=0.025,
        aug=0.0,
        pair=0.0,
    )
    settings = {
        "wide": dict(width=2048, mid=768, drop=0.35, aug=0.055, epochs=23, lr=0.0025),
        "margin": dict(
            dual=True,
            loss="margin",
            fraction=0.07,
            pair=0.19,
            aug=0.07,
            epochs=20,
            drop=0.32,
        ),
        "prior": dict(
            dual=True, powers=0.22, fraction=0.32, pair=0.26, epochs=20, drop=0.37
        ),
        "reverse": dict(
            width=2048,
            mid=640,
            drop=0.34,
            aug=0.065,
            epochs=22,
            lr=0.00265,
            loss="margin",
            fraction=0.12,
            powers=0.11,
            reverse=0.40,
        ),
        "views": dict(
            width=2048,
            mid=640,
            drop=0.31,
            aug=0.045,
            epochs=25,
            lr=0.0023,
            loss="margin",
            fraction=0.12,
            powers=0.07,
            reverse=0.23,
            skip=True,
            viewdrop=0.18,
        ),
        "competitive": dict(
            width=2048,
            mid=640,
            drop=0.29,
            aug=0.05,
            epochs=24,
            lr=0.0023,
            loss="margin",
            fraction=0.09,
            powers=0.12,
            reverse=0.28,
            skip=True,
            dual=True,
            pair=0.24,
        ),
    }
    return {**base, **settings[name]}


def coords(data, ii):
    """Map a minibatch permutation to nonzero coordinates in a CSR label matrix."""
    off, tar = data
    start = off[ii]
    size = off[ii + 1] - start
    rows = torch.repeat_interleave(size)
    cols = tar[
        torch.arange(len(rows), device=ii.device)
        + (start - size.cumsum(0) + size)[rows]
    ]
    return rows, cols, size


def loss(z, p, pos, neg, wt):
    """Retrieval competes over all targets. Response uses measured entries only."""
    from .._stack.broadmodel import score

    n = len(z)
    a = z[:, 0]
    i, j, c = pos

    def mean0(x):
        return x.sum() / n

    b = a
    if p["loss"] == "margin":
        b = a.clone()
        b[i, j] -= 0.61
    dy = F.log_softmax(b, 1)[i, j]
    mass = ((1.0 - p["fraction"]) / c[i] + p["fraction"]) * wt[j]
    main = mean0(-mass * dy)
    if p.get("reverse"):
        # Reciprocal recovery of a ligand within a protein's minibatch.
        ra = F.log_softmax(a, 0)[i, j]
        main = main + p["reverse"] * mean0(-mass * ra)
    if not p["dual"]:
        return main
    k, v, d = neg
    o, r = z[:, 1], z[:, 2]
    w = (c + d).float()
    obs = F.log_softmax(o, 1)
    recorded = mean0(-obs[i, j] / w[i]) + mean0(-obs[k, v] / w[k])
    active, weak = r[i, j], r[k, v]
    response = mean0(F.softplus(-active) / w[i]) + mean0(F.softplus(weak) / w[k])
    pressure = torch.zeros(n, device=z.device)
    pressure.index_add_(0, k, torch.exp(weak.clamp(-22.0, 22.0)))
    pair = mean0(F.softplus(torch.log(pressure[i].clamp_min(1.0e-18)) - active) / c[i])
    combined = mean0(-F.log_softmax(score(z), 1)[i, j] * mass)
    return (
        0.72 * main
        + 0.32 * combined
        + 0.24 * recorded
        + 0.36 * response
        + p["pair"] * pair
    )


def _coords_for(matrix, device):
    return tuple(
        torch.as_tensor(x.astype("i8"), device=device)
        for x in (matrix.indptr, matrix.indices)
    )


def unpack(x, start, end):
    """Undo the 16-molecule packing of five views of 2,048 bits each."""
    if start % 16:
        raise ValueError("The packed molecule offset must be divisible by 16.")
    tile = x[:, start // 16 : (end + 15) // 16].transpose(1, 3, 0, 2).copy()
    return tile.view("u1").reshape(-1, 5, 256)[: end - start]


def prepare(root, era, device, probe=False):
    from .._stack.broadbank import both

    w = folder(root)
    rows = read(w / "parts.npz", era)[era]
    nrows = {"all": 1194569, "early": 850201}[era]
    if rows.shape != (nrows,) or rows.min() < 0 or len(np.unique(rows)) != nrows:
        raise ValueError("Missing or duplicated Broad molecular training rows.")
    info = read(w / era / "shape.npz", "ref", "n")
    if not np.array_equal(rows, info["ref"]) or len(rows) != int(info["n"]):
        raise ValueError("Broad packed molecules and the label split disagree.")
    x = np.load(w / era / "matrix.npy", mmap_mode="r")
    if x.shape != (5, math.ceil(len(rows) / 16), 32, 16) or x.dtype != np.uint64:
        raise ValueError("Unexpected packed Broad fingerprint bank.")
    a, b = both(era)
    if a.shape != (len(rows), BROAD_TARGETS) or b.shape != a.shape:
        raise ValueError("Invalid Broad labels or target axis.")
    count = torch.as_tensor(np.asarray(a.sum(0)).ravel().astype("f"), device=device)
    n = 32 if probe else len(rows)
    packed = torch.empty((n, 5, 256), dtype=torch.uint8, device=device)
    for i in range(0, n, 16384):
        tile = unpack(x, i, min(i + 16384, n))
        packed[i : i + len(tile)].copy_(torch.from_numpy(tile))
    if not packed[:, 0].any(1).all():
        raise ValueError("Empty Morgan fingerprints in the training bank.")
    return (
        packed,
        _coords_for(a[:n], device),
        _coords_for(b[:n], device),
        count,
        len(rows),
    )


def train(path, stem, bank, probe=False):
    from .._stack.broadmodel import Model

    name, raw_seed = stem.split("_")
    seed = int(raw_seed)
    p = configuration(name)
    x, active, weak, count, n = bank
    device = x.device
    gpu = device.type == "cuda"
    steps = math.ceil(n / p["bs"])
    torch.manual_seed(seed)
    weight = (count + 8.0) ** (-p["powers"])
    weight = weight / (weight * count).sum() * count.sum()
    net = Model(p).to(device)
    opt = torch.optim.AdamW(
        net.parameters(), lr=p["lr"], weight_decay=p["decay"], fused=gpu, eps=1.0e-8
    )
    sch = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        p["lr"],
        epochs=p["epochs"],
        steps_per_epoch=steps,
        pct_start=0.12,
        final_div_factor=12.0,
    )
    begin, history = 0, []
    if not probe and partial(path).exists():
        begin, history = resume_state(path, p, seed, net, opt, sch, device)
    for ep in range(begin, p["epochs"]):
        net.train()
        total = torch.zeros((), device=device)
        indices = torch.randperm(len(x), device=device)
        for ii in torch.tensor_split(indices, 1 if probe else steps):
            opt.zero_grad(set_to_none=True)
            pos = coords(active, ii)
            neg = coords(weak, ii) if p["dual"] else None
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=gpu):
                z = net(x[ii])
            value = loss(z, p, pos, neg, weight)
            value.backward()
            opt.step()
            sch.step()
            total += value.detach()
        if not torch.isfinite(total):
            raise FloatingPointError(stem)
        if probe:
            return float(total)
        history.append(dict(epoch=ep + 1, loss=float(total) / steps))
        print(stem, history[-1], flush=True)
        if (ep + 1) % 5 == 0 and ep + 1 < p["epochs"]:
            progress_state(path, p, seed, net, opt, sch, device, history)
    finish(
        path,
        dict(
            weights=net.state_dict(),
            cfg=p,
            seed=seed,
            epoch=p["epochs"],
            history=history,
        ),
    )


def verify(path, stem):
    from .._stack.broadmodel import Model

    key, seed = stem.split("_")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    cfg = configuration(key)
    if ck["cfg"] != cfg or ck["seed"] != int(seed) or ck["epoch"] != cfg["epochs"]:
        raise ValueError(f"Head parameters differ from {stem}.")
    Model(cfg).load_state_dict(ck["weights"], strict=True)
