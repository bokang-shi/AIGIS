"""Fit the multiview and receptor-programme model on archived or group-disjoint rows.

Supply an ESM, domain or other intrinsic feature matrix in catalogue order.
For inference on new proteins the same feature construction is required.
"""

import argparse
import json
import math
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from aigis.phase15.molecular.assets import Assets, sha256
from aigis.phase15.molecular.objectives import joint_loss
from aigis.phase15.molecular.train import _update
from aigis.phase17.programmes import PanelViews, panel_defaults, programme_loss
from aigis.phase17.refit import (
    StudyBank,
    allocate,
    checkpoint,
    digest,
    training_settings,
)
from aigis.phase17.rotation import Allocation


def settings(variant, which, *, transfer=False, epochs=None, batch=None, small=False):
    c = training_settings(which, "full")
    c.update(
        panel_defaults(),
        epochs=8 if transfer else 18,
        batch=480,
        lr=0.0016 if transfer else 0.00205,
        lower_rate=0.11 if transfer else 1.0,
    )
    for term in variant.split("-"):
        if term == "joint":
            continue
        if term == "feedback":
            c["feedback"] = True
        elif term == "iid":
            c["independent"] = True
        elif term == "mean":
            c["programmes"] = 1
        elif term == "wide":
            c.update(programmes=7, protein_width=896, latent_rank=192, batch=352)
        elif term == "pooled":
            c["pooled_views"] = False
        elif term == "assay":
            c.update(within=1.1, measured=0.94, activity_weight=0.8)
        elif term == "shared":
            c.update(
                mixture_weight=0.0,
                direct_weight=0.0,
                shared_weight=0.92,
                activity_weight=0.6,
            )
        elif term == "study":
            c.update(observation_weight=0.5, shared_weight=0.42, mixture_weight=0.34)
        elif term == "latent":
            c.update(align=0.0, programmes=6, fixed_dropout=0.23, shared_weight=0.51)
        elif term == "span":
            c.update(reverse=0.62, inv=0.34, observation_weight=0.26)
        else:
            raise ValueError("Unknown architecture " + term)
    if small:
        c.update(
            token=24,
            heads=4,
            latent=32,
            width=48,
            graph=48,
            protein_width=48,
            mixdepth=1,
            depth=1,
            latent_rank=16,
        )
    if epochs is not None:
        c["epochs"] = epochs
    if batch is not None:
        c["batch"] = batch
    if c["epochs"] < 1 or c["batch"] < 2:
        raise ValueError("Training requires nonempty epochs and minibatches")
    return c


def objective(c, output, sign, labels, prior, late):
    fusion, direct, shared, programme, weights, alignment = output
    panel, assay = programme_loss(
        programme, sign, labels, feedback=c["feedback"], independent=c["independent"]
    )
    loss = (
        alignment * c["align"]
        + c["observation_weight"] * panel
        + c["activity_weight"] * assay
    )
    for name, y in [("mixture", fusion), ("direct", direct), ("shared", shared)]:
        if c[name + "_weight"] > 0:
            loss = loss + c[name + "_weight"] * joint_loss(
                y, sign, labels, prior, c, late
            )
    return loss, torch.stack(
        [
            loss.detach(),
            panel.detach(),
            assay.detach(),
            weights.detach().mean(),
            programme.log_probability.exp().square().sum(1).mean().detach(),
        ]
    )


def features(path, key):
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as mag:
            array = mag[key]
    else:
        array = np.load(path, allow_pickle=False)
    if array.ndim < 2 or len(array) < 2 or not np.isfinite(array).all():
        raise ValueError("Expected finite descriptor rows")
    return np.ascontiguousarray(array.reshape(len(array), -1), dtype="f")


@dataclass
class ProgrammeTask:
    bank: object
    plan: object
    descriptor: torch.Tensor
    metadata: dict

    def __post_init__(self):
        if (
            self.descriptor.ndim != 2
            or self.descriptor.shape[0] != self.plan.targets
            or not self.descriptor.isfinite().all()
        ):
            raise ValueError("Wrong descriptor dimensions")
        if len(self.plan.ids) < 2:
            raise ValueError("Too few training molecules")


def prepare_model(task, c, initial):
    bank, plan, rec = task.bank, task.plan, task.descriptor
    net = PanelViews(c, plan.targets, rec.shape[1]).to(bank.device)
    if initial is not None:
        if task.metadata.get("restricted_axis", False):
            raise ValueError("Restricted catalogues require training from scratch")
        original = torch.load(initial, map_location="cpu", weights_only=True, mmap=True)
        if original.get("era") != "all" or "manifest" in original:
            raise ValueError("Initial weights must come from a historical fit")
        spec = original["config"]
        if any(
            spec[k] != c[k]
            for k in ("token", "latent", "width", "language", "roles", "residual")
        ):
            raise ValueError("Initial weights do not match the molecular schema")
        difference = net.load_state_dict(original["state"], strict=False)
        if difference.unexpected_keys or set(difference.missing_keys) != {
            k for k in net.state_dict() if k.startswith("programme.")
        }:
            raise ValueError("Only the new programme weights may be absent")
    else:
        bank.initialise(net, plan, c["seed"])
    net.programme.calibrate(rec)
    return net


def train(
    task, c, folder, *, initial=None, regime="history", minimum=0, stop_after=None
):
    """The same routine handles a donor-restricted row bank and a complete historical registry."""
    if regime not in ("history", "full"):
        raise ValueError("Historical or fully rotating fits only")
    bank, plan, rec = task.bank, task.plan, task.descriptor
    device = bank.device
    cuda = device.type == "cuda"
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    journal = folder / "fit.json"
    resume = folder / "resume.pt"
    final = folder / "final.pt"
    counts = np.bincount(plan.records[:, 2], minlength=plan.targets)
    prior = (plan.positives + 12.0) ** (-c["inv"])
    prior = prior / np.average(prior, weights=plan.positives)
    prior = torch.as_tensor(prior, dtype=torch.float32, device=device)
    support = torch.as_tensor(counts, dtype=torch.float32, device=device)
    meta = {
        "schema": 1,
        "config": c,
        "inputs": task.metadata,
        "features": digest(rec.detach().cpu().numpy()),
        "targets": int(plan.targets),
        "width": rec.shape[1],
        "initial": None if initial is None else sha256(initial),
        "regime": regime,
        "molecules": len(plan.ids),
        "records": len(plan.records),
        "train": digest(plan.records),
    }
    if journal.exists():
        if json.loads(journal.read_text(encoding="utf8")) != meta:
            raise ValueError("Inputs or configuration changed, choose a new directory")
    else:
        with journal.open("x", encoding="utf8") as stream:
            json.dump(meta, stream, indent=2, sort_keys=True)
    if final.is_file():
        h = torch.load(final, map_location="cpu", weights_only=True, mmap=True)
        if h["programme"] != meta or h["epoch"] != c["epochs"]:
            raise ValueError("Invalid existing checkpoint")
        return final
    start = 0
    progress = []
    torch.manual_seed(c["seed"])
    net = prepare_model(task, c, initial)
    encoder = [p for k, p in net.named_parameters() if not k.startswith("programme.")]
    rates = [c["lr"] * c["lower_rate"], c["lr"]]
    groups = [
        {"params": encoder, "lr": rates[0]},
        {"params": net.programme.parameters(), "lr": rates[1]},
    ]
    opt = torch.optim.AdamW(groups, weight_decay=c["wd"], fused=cuda)
    batch = c["batch"]
    n = len(plan.ids)
    steps = n // batch + int(n % batch > 1)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        rates,
        epochs=c["epochs"],
        steps_per_epoch=steps,
        pct_start=0.11,
        div_factor=10.0,
        final_div_factor=19.0,
        cycle_momentum=False,
    )
    if resume.exists():
        state = torch.load(resume, map_location="cpu", mmap=True, weights_only=True)
        if meta != state["programme"]:
            raise ValueError("Resume settings do not match the saved programme fit")
        net.load_state_dict(state["state"])
        start = state["epoch"]
        if start == c["epochs"]:
            del state
            resume.rename(final)
            return final
        opt.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        torch.set_rng_state(state["cpu_rng"])
        if cuda:
            torch.cuda.set_rng_state(state["cuda_rng"])
        progress = state["progress"]
        del state
        # Windows cannot replace a memory-mapped optimizer state.
        for data in opt.state.values():
            for k, x in data.items():
                if torch.is_tensor(x) and x.device.type == "cpu":
                    data[k] = x.clone()
    print(
        "model",
        folder.name,
        sum(p.numel() for p in net.parameters()),
        "train",
        n,
        "targets",
        plan.targets,
        "start",
        start,
        flush=True,
    )
    for epoch in range(start, c["epochs"]):
        if shutil.disk_usage(folder).free < minimum:
            raise OSError("Paused at minimum free space")
        then = time.monotonic()
        net.train()
        order = plan.order(regime, c["seed"] + 17 * epoch, c)
        running = torch.zeros(5, device=device)
        seen = 0
        for i, (index, y) in enumerate(plan.batches(order, device, batch)):
            with torch.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=cuda
            ):
                output = net.components(bank.inputs(index), rec, support)
            loss, stats = objective(
                c,
                output,
                bank.source_sign[index],
                y,
                prior,
                float(epoch >= 0.7 * c["epochs"]),
            )
            _update(net, opt, schedule, loss, c["gradient"])
            seen += len(index)
            running.add_(stats, alpha=len(index))
            if i == 0 and epoch == 0:
                print(
                    "first",
                    float(loss.detach()),
                    torch.cuda.max_memory_reserved() // 2**20 if cuda else 0,
                    flush=True,
                )
            del output, loss
        if seen != len(plan.ids) or i + 1 != steps:
            raise ArithmeticError("Inconsistent training batches")
        stats = (running / seen).tolist()
        if not all(math.isfinite(x) for x in stats):
            raise FloatingPointError("Non-finite loss")
        entry = dict(
            epoch=epoch + 1,
            seconds=time.monotonic() - then,
            gpu_reserved_mib=torch.cuda.max_memory_reserved() // 2**20 if cuda else 0,
            **dict(
                zip(
                    ["total", "selection", "conditional", "gate", "concentration"],
                    stats,
                    strict=True,
                )
            ),
        )
        progress.append(entry)
        print(folder.name, entry, flush=True)
        state = {
            "programme": meta,
            "state": net.state_dict(),
            "epoch": epoch + 1,
            "progress": progress,
            "support": support,
        }
        if epoch + 1 != c["epochs"]:
            state.update(
                optimizer=opt.state_dict(),
                schedule=schedule.state_dict(),
                cpu_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state() if cuda else None,
            )
        checkpoint(resume, state, minimum)
        del state
        if epoch + 1 == stop_after and epoch + 1 < c["epochs"]:
            return resume
    resume.rename(final)
    return final


def restore(path, features, device):
    item = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    meta = item["programme"]
    c = meta["config"]
    if (
        meta["features"] != digest(np.asarray(features, dtype="f"))
        or item["epoch"] != c["epochs"]
    ):
        raise ValueError(
            "Expected the fitted descriptor axis and a finished checkpoint"
        )
    with torch.device("meta"):
        net = PanelViews(c, meta["targets"], meta["width"])
    net.load_state_dict(item["state"], strict=True, assign=True)
    return net.to(device).eval(), item["support"].to(device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("assets", "development", "graph-cache", "descriptors", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--key", default="global_mean")
    parser.add_argument("--packed", type=Path, nargs=2)
    parser.add_argument("--initial", type=Path)
    parser.add_argument("--tasks", type=int, nargs="+", default=[1])
    parser.add_argument("--regime", choices=("history", "full"), default="history")
    parser.add_argument("--variants", nargs="+", default=["joint"])
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--min-free-gib", type=float, default=0.0)
    parser.add_argument("--gpu-fraction", type=float, default=0.925)
    args = parser.parse_args()
    torch.cuda.set_per_process_memory_fraction(args.gpu_fraction)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    bank = StudyBank(
        Assets(args.assets), args.graph_cache, args.development, device, args.packed
    )
    rec = torch.as_tensor(features(args.descriptors, args.key), device=device)
    for task_id in args.tasks:
        which = Allocation.task(task_id)
        if args.regime == "history" and which.key != 0:
            raise ValueError("Historical fits do not require repeated rotations")
        plan, _, _ = allocate(bank, which, args.regime)
        info = {
            "source": bank.tag,
            "arm": which.arm,
            "fold": which.key if args.regime == "full" else None,
        }
        target = ProgrammeTask(bank, plan, rec, info)
        for variant in args.variants:
            c = settings(
                variant,
                which,
                transfer=args.initial is not None,
                epochs=args.epochs,
                batch=args.batch,
            )
            path = args.out / args.regime / which.name / variant
            out = train(
                target,
                c,
                path,
                initial=args.initial,
                regime=args.regime,
                minimum=int(args.min_free_gib * 2**30),
            )
            print(out, sha256(out), flush=True)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
