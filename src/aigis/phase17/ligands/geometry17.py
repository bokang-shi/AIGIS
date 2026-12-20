"""Retrieve graph and language views using a bank of *training* molecules.

features(i) supplies activations of a block of training molecules. Every
returned identifier indexes training, never the query or the full database.
"""

import numpy as np
import torch
from torch.nn import functional as F


@torch.inference_mode()
def retrieve(
    probes,
    features,
    mean,
    sd,
    projection,
    degree,
    *,
    device="cpu",
    sequence=None,
    chunk=576,
    block=6656,
    width=24,
):
    if width <= 0 or width > 64:
        raise ValueError("Invalid window")
    t = lambda x: torch.as_tensor(x, device=device)
    degree = np.asarray(degree)
    order = np.arange(len(degree)) if sequence is None else np.asarray(sequence)
    if not np.array_equal(np.sort(order), np.arange(len(degree))):
        raise ValueError("Search must visit each selected reference once")
    mu = t(mean)
    scale = t(sd)
    transform = t(projection)

    def rotate(x):
        row = t(x)
        u = (
            F.normalize((row - mu) / (scale + scale.mean() * 0.055 + 1.0e-6), dim=-1)
            * (row != 0).any(1)[:, None]
        )
        return u, F.normalize(u @ transform, dim=-1)

    q, v = rotate(probes)
    n = len(q)
    limits = {"all": min(192, len(degree)), "panel": min(64, int(np.sum(degree >= 5)))}
    if min(limits.values()) < width:
        raise ValueError("Insufficient eligible donor molecules")
    pool = {
        name: (
            torch.full((n, k), -2.0, device=device),
            torch.zeros((n, k), device=device, dtype=torch.int32),
        )
        for name, k in limits.items()
    }

    def merge(name, sims, ids, sl):
        k = limits[name]
        sa, ia = pool[name]
        s, j = sims.topk(min(k, len(ids)), dim=1)
        packed = torch.cat([sa[sl], s], dim=1)
        keys = torch.cat([ia[sl], ids[j].int()], dim=1)
        p, r = packed.topk(k, dim=1)
        sa[sl] = p
        ia[sl] = keys.gather(1, r)

    for start in range(0, len(order), block):
        ix = order[start : start + block]
        raw, basis = rotate(features(ix))
        valid = raw.abs().sum(1) > 0
        rows = t(ix)
        panel = t(np.flatnonzero(degree[ix] >= 5))
        for begin in range(0, n, chunk):
            sl = slice(begin, begin + chunk)
            sim = v[sl] @ basis.T
            sim.mul_(0.56).add_(q[sl] @ raw.T, alpha=0.44)
            sim[:, ~valid] = -2.0
            merge("all", sim, rows, sl)
            if len(panel):
                merge("panel", sim.index_select(1, panel), rows[panel], sl)
            del sim
        del raw, basis
    dst = {"valid": (q.abs().sum(1) > 0).cpu().numpy()}
    for key, (scores, ids) in pool.items():
        take = scores[:, :width].cpu().numpy()
        if (
            not np.isfinite(take).all()
            or take.min() < -1.01
            or np.any(np.diff(take, axis=1) > 1.0e-6)
        ):
            raise ValueError("Invalid donor similarities")
        dst[key] = take
        dst[key + "_i"] = ids[:, :width].cpu().numpy()
    return dst
