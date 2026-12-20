"""Refit selected Phase XV molecular networks into a new, separate model directory.

Run one job at a time. Nothing trains on import or on the inference path.
"""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .assets import Assets, sha256
from .encoders import matmul
from .engine import fingerprint_input
from .models import (
    Chemical,
    Network,
    TwoView,
    adapter_settings,
    fusion_settings,
    joint_settings,
    projected_teacher,
)
from .objectives import adapter_loss, fusion_loss, joint_loss
from .training_data import AdapterTraining, FusionTraining, JointTraining, Registry


def _save(dest, **state):
    dest.parent.mkdir(exist_ok=True, parents=True)
    part = dest.with_suffix(".partial")
    if dest.exists():
        raise FileExistsError(dest)
    with part.open("xb") as stream:
        torch.save(state, stream)
    part.rename(dest)


def _optim(net, lr, decay):
    return torch.optim.AdamW(
        net.parameters(),
        lr=lr,
        weight_decay=decay,
        fused=next(net.parameters()).is_cuda,
    )


def _update(net, opt, scheduler, value, clip):
    opt.zero_grad(set_to_none=True)
    value.backward()
    nn.utils.clip_grad_norm_(net.parameters(), clip)
    opt.step()
    scheduler.step()


def _report(name, epoch, loss):
    if not np.isfinite(loss).all():
        raise FloatingPointError(f"Non-finite loss on {name} epoch {epoch}")
    print(name, epoch, loss, flush=True)


def fit_fusion(data, dest):
    p = fusion_settings()
    torch.manual_seed(p["seed"])
    device = data.packed.device
    net = Network(p).to(device)
    opt = _optim(net, p["lr"], p["decay"])
    steps = sum(math.ceil(task.n / p["bs"]) for task in data.tasks)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        p["lr"],
        epochs=p["epochs"],
        steps_per_epoch=steps,
        pct_start=0.12,
        final_div_factor=15.0,
    )
    counts = torch.as_tensor(data.count[:, 0].astype("f"), device=device)
    freq = (counts + 8.0) ** (-p["powers"])
    freq *= (counts.sum(1) / (freq * counts).sum(1))[:, None]
    history = []
    for epoch in range(p["epochs"]):
        net.train()
        avg = torch.zeros(3, device=device)
        rng = np.random.default_rng(p["seed"] + 31 * epoch)
        tasks = [
            (e, b)
            for e, task in enumerate(data.tasks)
            for b in task.batches(p["bs"], rng)
        ]
        rng.shuffle(tasks)
        if len(tasks) != steps:
            raise ValueError("Unexpected endpoint minibatch count")
        for e, batch in tasks:
            q = batch[0]
            inputs = (
                fingerprint_input(data.packed[q]),
                data.graph[q] if e != 2 else None,
                data.text[q] if e != 2 else None,
            )
            val = fusion_loss(net, e, inputs, batch, freq)
            _update(net, opt, sched, val, 5.0)
            avg[e] += val.detach() * len(q)
        values = (avg.cpu().numpy() / np.array([t.n for t in data.tasks])).tolist()
        _report("fusion01", epoch + 1, values)
        history.append(dict(epoch=epoch + 1, loss=values))
    _save(
        dest,
        options=p,
        epoch=p["epochs"],
        name="fusion01",
        weights=net.state_dict(),
        history=history,
        normalisation=data.state,
    )


def fit_joint(data, folder, era):
    c = joint_settings()
    torch.manual_seed(c["seed"])
    model = Chemical(c).to(data.device)
    valid, count = data.selection(era)
    for cycle, epochs in enumerate(c["cycles"]):
        dest = folder / f"cycle{cycle}.pt"
        if cycle == 0 and dest.exists():
            prev = torch.load(dest, map_location="cpu", weights_only=True)
            if prev["era"] != era or prev["cfg"] != c or prev["cycle"] != 0:
                raise ValueError("Incompatible first training cycle")
            model.load_state_dict(prev["state"])
            del prev
            continue
        seed = c["seed"] + cycle * 31
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        if cycle == 0:
            model.mu.copy_(data.centre(valid, seed))
        freq = (count + 12.0) ** (-c["inv"])
        freq /= (freq * count).sum() / count.sum()
        weight = torch.as_tensor(freq, device=data.device)
        batch = c["batch"]
        lr = c["lr"] * (0.33 if cycle else 1.0)
        opt = _optim(model, lr, c["wd"])
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt,
            lr,
            epochs=epochs,
            steps_per_epoch=math.ceil(len(valid) / batch),
            pct_start=0.11,
            div_factor=9.0,
            final_div_factor=21.0,
            cycle_momentum=False,
        )
        model.train()
        for epoch in range(epochs):
            total = torch.zeros((), device=data.device)
            order = rng.permutation(valid)
            for j, (x, g, mask, sign, labels) in enumerate(data.batches(order, batch)):
                pred, _ = model(x, g, mask)
                value = joint_loss(pred, sign, labels, weight, c, cycle)
                _update(model, opt, sched, value, c["gradient"])
                total += value.detach()
            _report(f"joint/{era}/{cycle}", epoch + 1, float(total) / (j + 1))
        _save(
            dest,
            state=model.state_dict(),
            cfg=c,
            era=era,
            cycle=cycle,
            train_count=len(valid),
            active=int(count.sum()),
            pairs=int(data.count[valid].sum()),
        )


def fit_adapter(data, assets, dest, era, tag):
    c = adapter_settings(tag)
    device = data.packed.device
    torch.manual_seed(c["seed_fit"])
    teacher, available = projected_teacher(assets, era, device)
    net = TwoView(c).to(device)
    eligible = (
        np.flatnonzero(data.early) if era == "early" else np.arange(len(data.packed))
    )
    counts = torch.as_tensor(
        np.asarray(data.active[eligible].sum(0)).ravel().astype("f"), device=device
    )
    if not available[counts > 0].all():
        raise ValueError("Broad teacher is missing active proteins")
    rows = torch.as_tensor(eligible, device=device)
    part = rows[torch.randperm(len(rows), device=device)[:65536]]
    net.mu.copy_(sum(data.graph[i].sum(0) for i in part.split(4096)) / len(part))
    weight = (counts + 8.0) ** (-c["boost"])
    weight *= counts.sum() / (weight * counts).sum()
    opt = _optim(net, c["lr"], c["wd"])
    steps = math.ceil(len(rows) / c["b"])
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        c["lr"],
        epochs=c["steps"],
        steps_per_epoch=steps,
        pct_start=0.13,
        cycle_momentum=False,
        final_div_factor=15.0,
    )
    history = []
    for ep in range(c["steps"]):
        net.train()
        total = torch.zeros((), device=device)
        for batch in torch.tensor_split(
            rows[torch.randperm(len(rows), device=device)], steps
        ):
            pos = data.coords(batch, 0)
            neg = data.coords(batch, 1)
            with torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"
            ):
                h, y = teacher(data.packed[batch], c)
                j, g, _ = net(data.graph[batch], h, y, available)
            value = adapter_loss(j, available, pos, neg, weight, c, True)
            value += c["graph"] * adapter_loss(g, available, pos, neg, weight, c, False)
            _update(net, opt, sched, value, 3.0)
            total += value.detach()
        history.append(float(total) / steps)
        _report(f"{tag}/{era}", ep + 1, history[-1])
    _save(
        dest,
        state=net.state_dict(),
        cfg=c,
        era=era,
        epochs=history,
        base_hash=sha256(assets.teacher(era)),
    )


def train(root, directory, model, *, device="cuda", era="all", w_cache=None):
    """Train from the masked reference registry only. Never replace an existing final model."""
    assets = Assets(root)
    dest = Path(directory).resolve()
    if dest.is_relative_to(assets.root.resolve()):
        raise ValueError("Supply a new model directory outside the reference tree")
    if era not in ("all", "early"):
        raise ValueError("Choose all or early")
    if model == "fusion01":
        if era != "all":
            raise ValueError("The masked fusion01 reference is shared across eras")
        path = dest / "fusion01/model.pt"
    elif model == "shared":
        path = dest / "joint/shared" / era / "cycle1.pt"
    elif model in ("coupled", "hard"):
        path = dest / "adapt" / model / era / "model.pt"
    else:
        raise ValueError("Unknown molecular branch")
    if path.exists():
        raise FileExistsError(path)
    registry = Registry.load(assets)
    device = torch.device(device)
    with matmul("high" if device.type == "cuda" else "highest"):
        if model == "fusion01":
            fit_fusion(FusionTraining(assets, registry, device), path)
        elif model == "shared":
            fit_joint(
                JointTraining(assets, registry, device, w_cache), path.parent, era
            )
        else:
            fit_adapter(
                AdapterTraining(assets, registry, device, w_cache),
                assets,
                path,
                era,
                model,
            )
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("model", choices=["fusion01", "shared", "coupled", "hard"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--era", choices=["all", "early"], default="all")
    p.add_argument("--w-cache", type=Path)
    args = p.parse_args()
    print(
        train(
            args.root,
            args.output,
            args.model,
            device=args.device,
            era=args.era,
            w_cache=args.w_cache,
        )
    )
