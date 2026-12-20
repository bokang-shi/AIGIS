"""The three B-only auxiliary logits inside General. The ppb label denotes a local control."""

import math

import numpy as np
import torch
from scipy.sparse import csr_matrix
from torch import nn
from torch.nn import functional as F

from ..molecular.assets import TARGETS, read
from ..molecular.encoders import matmul
from .data import HEADS


def options(name):
    if name not in HEADS:
        raise ValueError("Unknown B-only auxiliary expert")
    opt = dict(
        lr=0.003,
        bs=2048,
        drop=0.36,
        epochs=20,
        scale=True,
        loss="mass",
        width=1024,
        inner=512,
        n=5,
        eps=1.0e-8,
        decay=0.025,
    )
    if name == "ppb":
        opt.update(
            lr=0.001,
            bs=500,
            n=1,
            width=1000,
            inner=500,
            scale=False,
            drop=0.2,
            loss="bce",
            eps=1.0e-7,
            decay=0.0,
            epochs=40,
        )
    elif name == "balanced":
        opt.update(loss="mix", drop=0.4, width=1536)
    return opt


def library(bank):
    block = bank.outputs / "local/B"
    n = int(read(block / "shape.npz", "n")["n"])
    cols = np.load(block / "matrix.npy", mmap_mode="r")
    bits = cols.transpose(1, 3, 0, 2).copy().view("u1").reshape(-1, 5, 256)[:n]
    rows = read(bank.legacy / "analogues/indices/B.npz", "observations")["observations"]
    if n != 411980 or len(rows) != 689189 or not (rows[:, 3] == 1).all():
        raise ValueError("Expected the masked B-only training panel")
    active = csr_matrix(
        (np.ones(len(rows), "f"), (rows[:, 0], rows[:, 2])), shape=(n, TARGETS)
    )
    query = bank.features("calib")
    d = bank.data("calib")
    d = d[d.y == 1]
    truth = csr_matrix(
        (np.ones(len(d), "f"), (d.q, d.t)), shape=(len(query), TARGETS)
    ).sign()
    return bits, active, query, truth


def objective(scores, labels, name):
    if name == "ppb":
        return F.binary_cross_entropy_with_logits(scores.float(), labels)
    hit = labels / labels.sum(1, keepdim=True)
    target = 0.54 * hit + 0.46 * labels if name == "balanced" else hit
    return -(target * F.log_softmax(scores.float(), 1)).sum(1).mean()


def map10(pred, truth):
    order = np.argsort(-pred, axis=1)[:, :10]
    relevant = np.asarray(truth.sum(1)).ravel()
    hits = (
        np.asarray(truth[np.repeat(np.arange(len(pred)), 10), order.ravel()])
        .reshape(order.shape)
        .astype(float)
    )
    ap = (hits * np.cumsum(hits, axis=1) / np.arange(1, 11)[None]).sum(
        1
    ) / relevant.clip(1)
    return float(ap[relevant > 0].mean())


def train(bank, out, name, device):
    from .._stack.publicfit import inference, make, wide

    seed = 8251
    folder = out / bank.relative(bank.outputs) / "public_fits/B" / f"{name}_{seed}"
    folder.mkdir(parents=True, exist_ok=False)
    opt = options(name)
    torch.manual_seed(seed)
    bits, active, query, truth = library(bank)
    n, t = active.shape
    scale, nb, bs = opt["scale"], opt["n"], opt["bs"]
    q = torch.as_tensor(np.array(query[:, :nb], order="C"), device=device)
    x = torch.as_tensor(np.ascontiguousarray(bits[:, :nb]), device=device)
    counts = np.diff(active.indptr)
    if not (counts > 0).all():
        raise ValueError("Unexpected unlabelled compound in B-only panel")
    row = np.repeat(np.arange(n), counts)
    j = np.arange(len(row)) - (counts.cumsum() - counts)[row]
    col = np.full((n, int(counts.max())), t, "i4")
    col[row, j] = active.indices
    positives = torch.as_tensor(col, device=device).long()
    del bits, col, row, j
    model = make(opt, t).to(device)
    if not scale:
        for layer in model:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
    optimizer = (torch.optim.AdamW if scale else torch.optim.Adam)(
        model.parameters(),
        lr=opt["lr"],
        weight_decay=opt["decay"],
        eps=opt["eps"],
        fused=x.is_cuda,
    )
    if scale:
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            opt["lr"],
            epochs=opt["epochs"],
            steps_per_epoch=math.ceil(n / bs),
            pct_start=0.095,
            final_div_factor=15.0,
        )
    best = -1.0
    trace = []

    def state(epoch):
        return dict(
            name=name,
            tag="B",
            options=opt,
            params=model.state_dict(),
            epoch=epoch,
            seed=seed,
            t=t,
        )

    with matmul("high" if x.is_cuda else "highest"):
        for epoch in range(1, opt["epochs"] + 1):
            model.train()
            avg = 0.0
            for g in torch.randperm(n, device=device).split(bs):
                optimizer.zero_grad(set_to_none=True)
                h = wide(x[g], scale)
                y = h.new_zeros(len(g), t + 1)
                y.scatter_(1, positives[g], 1)
                with torch.autocast(
                    "cuda", dtype=torch.bfloat16, enabled=x.is_cuda and scale
                ):
                    logits = model(h)
                loss = objective(logits, y[:, :t], name)
                loss.backward()
                optimizer.step()
                if scale:
                    scheduler.step()
                avg = avg + loss.detach()
            score = inference(model, q, nb, scale)
            if not np.isfinite(score).all():
                raise FloatingPointError("Non-finite auxiliary head")
            metric = map10(score, truth)
            trace.append(
                dict(epoch=epoch, loss=float(avg) / math.ceil(n / bs), map10=metric)
            )
            if metric > best:
                best = metric
                # Only updates a best checkpoint produced in this brand new fit folder.
                tmp = folder / "best.partial"
                torch.save(state(epoch), tmp)
                tmp.replace(folder / "best.pt")
            print(name, trace[-1], flush=True)
        torch.save(
            dict(**state(opt["epochs"]), trace=trace, best=best), folder / "model.pt"
        )
