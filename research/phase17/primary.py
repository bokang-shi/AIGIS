"""Fit the signed target-set model using doubly held-out nominations for one outer fold."""

import argparse
import gc
import math
from pathlib import Path

import numpy as np
import torch

from aigis.phase15.molecular.assets import sha256
from aigis.phase17.primary import RootModel, criterion, protein_graphs, study_records
from research.phase17.competition import training_data


def index(v, idx, graph):
    x, ids, y, w = (a[idx] for a in v)
    mat = None if graph is None else graph[ids[:, :, None], ids[:, None, :]]
    return x, mat, y, w


def fit_simple(spec, train, graph, train_w, names, cfg):
    epochs, batch, seed = cfg["epochs"], cfg["batch"], cfg["seed"]
    device = train[0].device
    torch.manual_seed(seed)
    model = RootModel(
        names,
        8,
        mode=cfg["rel"],
        hidden=cfg["hidden"],
        interaction=cfg["latent"],
        drop=cfg["drop"],
    ).to(device)
    model.calibrate(train[0])
    opt = torch.optim.AdamW(
        model.parameters(), lr=0.0024, weight_decay=0.05, fused=device.type == "cuda"
    )
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        0.0024,
        epochs=epochs,
        steps_per_epoch=(len(train_w) + batch - 1) // batch,
        pct_start=0.16,
    )
    summary = []
    alpha = cfg["contrast"]
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for idx in torch.randperm(len(train_w), device=device).split(batch):
            opt.zero_grad(set_to_none=True)
            x, mat, y, w = index(train, idx, graph)
            pred = model(x, mat)
            loss = (
                criterion(pred, y, w, contrast=alpha, rank=cfg["rank"]) * train_w[idx]
            ).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            schedule.step()
            total += len(idx) * loss.detach()
        fit_loss = total.item() / len(train_w)
        if not math.isfinite(fit_loss):
            raise ArithmeticError("invalid loss")
        summary.append(fit_loss)
        if epoch in (0, 2, 5, epochs - 1):
            print("curve", spec, epoch, round(fit_loss, 4), flush=True)
    return model, summary


def config(name):
    k, seed = name.split("_")
    d = {
        "epochs": 11,
        "batch": 176,
        "seed": int(seed),
        "hidden": 72,
        "rel": "split",
        "latent": True,
        "drop": 0.16,
        "contrast": 0.49,
        "rank": 0.57,
    }
    if k == "full":
        d.update(rel="learned")
    elif k == "base":
        d.update(rel="none", latent=False)
    elif k == "implicit":
        d.update(rel="none")
    elif k == "strict":
        d.update(rel="biology")
    elif k == "exposure":
        d.update(rel="coverage")
    elif k == "pharm":
        d.update(contrast=1.46, rank=0.34)
    elif k == "joint":
        d.update(contrast=0.8, rank=1.05, epochs=16, hidden=96)
    elif k == "primary":
        d.update(rank=0.0, contrast=0.0)
    elif k != "split":
        raise KeyError(k)
    return d


def tensors(fields, y, w, target, group, device):
    names = sorted(fields)
    x = np.stack([fields[k] for k in names], axis=2).astype("f", copy=False)
    if (
        not np.isfinite(x).all()
        or (y & w).any()
        or target.min() < 0
        or y.shape != target.shape
        or len(group) != len(y)
    ):
        raise ValueError("Check labels and candidates")
    _, ix, count = np.unique(group, return_inverse=True, return_counts=True)
    weights = count[ix.ravel()].astype("f") ** (-0.19)
    train = tuple(
        torch.as_tensor(v, device=device) for v in (x, target.astype("i8"), y, w)
    )
    return names, train, torch.as_tensor(weights / weights.mean(), device=device)


def train(directory, rows, source, names, data, graph, weights, fold, spec, location):
    path = directory / (spec + ".pt")
    cfg = config(spec)
    if path.exists():
        ck = torch.load(path, map_location="cpu", weights_only=True)
        if (
            ck["fold"] != fold
            or ck["config"] != cfg
            or ck["source"] != source
            or ck["rows"] != rows.tolist()
            or ck["names"] != names
            or len(ck["fit_loss"]) != cfg["epochs"]
        ):
            raise ValueError("Changed training identity")
        return
    model, curve = fit_simple(
        spec, data, graph if cfg["rel"] != "none" else None, weights, names, cfg
    )
    tmp = path.with_suffix(".partial")
    torch.save(
        {
            "config": cfg,
            "fit_loss": curve,
            "fold": fold,
            "tag": location,
            "names": names,
            "weights": model.cpu().state_dict(),
            "rows": rows.tolist(),
            "source": source,
        },
        tmp,
    )
    tmp.rename(path)
    print(spec, "finished", sha256(path), flush=True)


def run(
    assets, panel, sources, packed, cache, dest, holdout, device, descriptors, variants
):
    if device.startswith("cuda"):
        torch.set_float32_matmul_precision("high")
    settings = [config(v) for v in variants]
    need = any(z["rel"] != "none" for z in settings)
    if need and descriptors is None:
        raise ValueError("Supply sequence descriptors for the protein relationships")
    fields, y, w, q, target = training_data(
        assets, panel, sources, packed, cache, dest, holdout, device, "primary"
    )
    with np.load(panel, allow_pickle=False) as raw:
        group = raw["group"][q]
    names, data, weight = tensors(fields, y, w, target, group, device)
    del fields
    gc.collect()
    graph = None
    key = {"parameters": sha256(dest / "fit.json")}
    if need:
        import hashlib

        v = protein_graphs(descriptors, study_records(assets))
        key["graph"] = hashlib.sha256(v.view("u1")).hexdigest()
        graph = torch.as_tensor(v, device=device)
        del v
    for spec in variants:
        train(dest, q, key, names, data, graph, weight, holdout, spec, cache.name)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("assets", "panel", "sources", "packed", "cache", "dest"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--descriptors", type=Path)
    cli.add_argument("--holdout", type=int, required=True)
    cli.add_argument("--device", default="cuda")
    cli.add_argument(
        "--variants",
        nargs="+",
        default=["split_5221", "base_5221", "pharm_7021", "implicit_5221"],
    )
    run(**vars(cli.parse_args()))


if __name__ == "__main__":
    main()
