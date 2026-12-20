"""Train the five selected graph and non-graph candidate list models."""

from __future__ import annotations

import math

import numpy as np
import torch
from torch.nn import functional as F

from ._inputs import blocks, development_rows, labels, truth
from ._state import finish, partial, progress_state, resume_state


def configuration(name):
    p = dict(
        name=name,
        dim=112,
        heads=4,
        latent=12,
        edge="all",
        group="all",
        depth=1,
        drop=0.20,
        bs=384,
        epoch=32,
        checks=[5, 10, 16, 24, 32],
        lr=0.0032,
        penalty=0.07,
        blend=0.15,
        loss="list",
        offset=0.8,
        power=0.76,
    )
    settings = {
        "lbase": dict(edge="none", depth=0),
        "lflat": dict(edge="none"),
        "lgraph": {},
        "ldense": dict(depth=2, dim=176, heads=6, drop=0.25, lr=0.0021),
        "lhot": dict(depth=2, loss="pair", blend=0.25, offset=1.1, lr=0.0026),
    }
    return {**p, **settings[name]}


def scale_parameters(x, device):
    """Robust tail normalisation learned on the first complete growth tile."""
    u = x.reshape(-1, x.shape[-1]).astype("d")
    med = np.median(u, axis=0)
    delta = np.abs(u - med)
    a, b = np.quantile(delta, [0.7, 0.97], axis=0)
    span = np.maximum(0.35 * a, np.maximum(0.018 * b, 0.0009 * delta.mean(0)))
    span = np.where(span < 1.0e-30, 1.0, span)
    u = np.arcsinh((u - med) / span)
    return [
        torch.as_tensor(v.astype("f"), device=device)
        for v in (med, span, u.mean(0), u.std(0).clip(0.3))
    ]


def cost(p, scores, y, power):
    w = power.float().clamp_min(1.0).pow(-p["power"])
    rel = y.float() * w[:, None]
    ce = -(rel * F.log_softmax(scores, 1)).sum() / rel.sum().clamp_min(1.0)
    binary = F.binary_cross_entropy_with_logits(scores, y.float(), reduction="none")
    b = (binary * w[:, None]).sum(1).mean()
    if p["loss"] == "pair":
        comp = F.softplus(scores[:, None, :] - scores[:, :, None])
        g = (1.0 - y.float())[:, None, :] * rel[:, :, None]
        pair = (g * comp).sum() / g.sum().clamp_min(1.0)
        ce = 0.58 * ce + 0.42 * pair
    return (1.0 - p["blend"]) * ce + p["blend"] * b


def _early_graph(device):
    """Retain the early-reference graph, including for the final checkpoint fit."""
    from .._stack import broadfields, broadlinks, listnet

    if device.type == "cuda":
        return listnet.graph("early")
    _, edge, links, cls, org, kind = broadlinks.resources("early")
    index, seq, esm, func = broadfields.structural()
    data = (
        edge,
        links.astype("f"),
        np.stack([cls, org, kind], -1),
        index,
        np.stack([seq, esm, func], 2),
    )
    return tuple(torch.as_tensor(v, device=device) for v in data)


def prepare(root, lock, device, probe=False):
    from .._stack.listnet import scale

    rows = development_rows(root, grow=True)
    n = 32 if probe else len(rows)
    ids = np.empty((n, 24), "i2")
    z = torch.empty((n, 24, len(lock["fields"])), dtype=torch.float16, device=device)
    prior = torch.empty((n, 24), dtype=torch.float32, device=device)
    for start, ix, x, names in blocks(root, lock, True, False, 1024 if probe else n):
        if start == 0:
            norm = scale_parameters(x, device)
        take = min(n - start, len(ix))
        span = slice(start, start + take)
        raw = torch.as_tensor(x[:take], device=device)
        p = raw[:, :, names.index("knn_hybrid")]
        if not (p[:, :-1] >= p[:, 1:]).all():
            raise ValueError(
                "Broad list candidates must follow descending hybrid score."
            )
        ids[span] = ix[:take]
        z[span] = scale(raw, norm).half()
        prior[span] = torch.log(p.clamp(1.0e-16))
    if not torch.isfinite(z).all():
        raise ValueError("Nonfinite scaled Broad features.")
    y, power = labels(truth(root, rows[:n]), ids)
    idx = torch.as_tensor(ids.astype("i8"), device=device)
    return (
        idx,
        z,
        prior,
        norm,
        names,
        torch.as_tensor(y, device=device),
        torch.as_tensor(power, device=device),
        len(rows),
    )


def train(path, stem, bank, probe=False):
    from .._stack.listnet import Rank, needs, relation

    key, raw_seed, selected = stem.split("_")
    seed, stop = int(raw_seed), int(selected)
    p = configuration(key)
    if stop not in p["checks"]:
        raise ValueError("Unknown Broad list checkpoint.")
    idx, z, prior, norm, names, y, power, n = bank
    device = z.device
    gpu = device.type == "cuda"
    torch.manual_seed(seed)
    net = Rank(p, names).to(device)
    opt = torch.optim.AdamW(
        net.parameters(), lr=p["lr"], weight_decay=p["penalty"], fused=gpu
    )
    steps = math.ceil(n / p["bs"])
    # The selected lgraph epoch is 24, on the same 32-epoch schedule as the other four.
    sch = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        p["lr"],
        total_steps=steps * p["epoch"],
        pct_start=0.12,
        div_factor=7.0,
        final_div_factor=14.0,
    )
    graph = _early_graph(device) if needs(net) else None
    begin, history = 0, []
    if not probe and partial(path).exists():
        begin, history = resume_state(path, p, seed, net, opt, sch, device)
    for ep in range(begin, stop):
        net.train()
        total = torch.zeros((), device=device)
        for j in torch.randperm(len(idx), device=device).split(p["bs"]):
            opt.zero_grad(set_to_none=True)
            rel = relation(graph, idx[j]) if graph is not None else None
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=gpu):
                score = net(z[j].float(), prior[j], rel)
                loss = cost(p, score, y[j], power[j])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            sch.step()
            total += loss.detach()
        if not torch.isfinite(total):
            raise FloatingPointError(stem)
        if probe:
            return float(total)
        history.append(dict(epoch=ep + 1, loss=float(total) / steps))
        print(stem, history[-1], flush=True)
        if ep + 1 < stop:
            progress_state(path, p, seed, net, opt, sch, device, history)
    finish(
        path,
        dict(
            parameters=p,
            model=net.state_dict(),
            seed=seed,
            norm=norm,
            names=names,
            epoch=stop,
        ),
    )


def verify(root, lock, path, stem):
    from .._stack.listnet import Rank

    key, seed, epoch = stem.split("_")
    cfg = configuration(key)
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck["parameters"] != cfg or ck["seed"] != int(seed) or ck["epoch"] != int(epoch):
        raise ValueError(f"List configuration differs from {stem}.")
    _, _, first, names = next(blocks(root, lock, True, False, 1024))
    if ck["names"] != names:
        raise ValueError(f"Wrong list feature order for {stem}.")
    expected = scale_parameters(first, torch.device("cpu"))
    for a, b in zip(ck["norm"], expected, strict=True):
        torch.testing.assert_close(a, b, rtol=0.0, atol=0.0)
    Rank(cfg, names).load_state_dict(ck["model"], strict=True)
