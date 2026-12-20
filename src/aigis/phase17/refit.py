"""Group-disjoint multiview training on the original AIGIS reference registry.

Two rotating development blocks can supplement the molecular fit. One block
is reserved for supervised ranking and one for comparison. Those roles never
share article, structure or scaffold groups in the supplied development index.
"""

import argparse
import hashlib
import itertools
import json
import math
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from aigis.phase15.molecular.assets import TARGETS, Assets, sha256
from aigis.phase15.molecular.evidence import measured_graphs
from aigis.phase15.molecular.models import joint_settings
from aigis.phase15.molecular.objectives import joint_loss
from aigis.phase15.molecular.precompute import open_cache
from aigis.phase15.molecular.train import _update
from aigis.phase15.molecular.training_data import (
    Registry,
    _language,
    _measured_ids,
    _packed_broad,
    _packed_measured,
    _store,
)
from aigis.phase16.molecular_views import ViewModel, view_settings

from .rotation import Allocation, verify_panel


def training_settings(which, regime):
    if regime not in ("full", "history", "adapt", "replay"):
        raise ValueError("Choose full, history, adapt or replay")
    c = joint_settings()
    c.update(
        view_settings(
            language=which.arm in ("views", "mol"), align=which.arm in ("views", "chem")
        )
    )
    c.update(epochs=18, batch=1088, lr=0.00212, wd=0.032, seed=which.seed)
    if regime in ("adapt", "replay"):
        c.update(epochs=5, lr=0.00034, batch=832, replay_factor=7)
    return c


class RecordPlan:
    """Gather the complete, ragged list of measurements for each selected molecule."""

    def __init__(self, training, panel, train_rows, n_reference, targets, extend=True):
        records = panel["records"]
        use = np.isin(records[:, 0], train_rows)
        rows = records[use].copy()
        self.targets = targets
        self.base = n_reference
        self.new = np.unique(rows[:, 0]) + n_reference
        rows[:, 0] += n_reference
        if extend:
            training = np.concatenate([training, rows], axis=0)
        self.records = training
        self.lengths = np.bincount(
            training[:, 0], minlength=n_reference + len(panel["fold"])
        )
        self.start = np.r_[0, self.lengths.cumsum()]
        if np.any(self.lengths[:n_reference] <= 0) or np.any(
            np.diff(training[:, 0]) < 0
        ):
            raise ValueError("Expected contiguous historical ligand records")
        self.ids = np.flatnonzero(self.lengths)
        self.positives = np.bincount(
            training[training[:, 3] > 0, 2], minlength=targets
        ).astype("f")

    def order(self, regime, seed, config):
        rng = np.random.default_rng(seed)
        if regime in ("full", "history"):
            return rng.permutation(self.ids)
        n_history = config["replay_factor"] * len(self.new)
        keep = rng.choice(self.base, n_history + len(self.new), replace=False)
        if regime == "adapt":
            keep[n_history:] = self.new
        return rng.permutation(keep)

    def batches(self, order, device, batch_size):
        if len(order) % batch_size == 1:
            # A final singleton cannot update batch normalization. Combine it into the prior batch.
            sizes = np.full(len(order) // batch_size, batch_size, dtype=np.int64)
            if not len(sizes):
                raise ValueError("At least two molecules required")
            sizes[-1] += 1
        else:
            sizes = np.diff(np.r_[np.arange(0, len(order), batch_size), len(order)])
        ptr = np.r_[0, sizes.cumsum()]
        lengths = self.lengths[order]
        offsets = np.r_[0, lengths.cumsum()]
        group = np.arange(len(order)) - np.repeat(ptr[:-1], sizes)
        cell = np.repeat(group, lengths)
        index = np.repeat(self.start[order] - offsets[:-1], lengths) + np.arange(
            offsets[-1]
        )
        labels = np.column_stack([cell, self.records[index][:, [2, 1, 3]]]).astype(
            np.int32
        )
        keys = torch.as_tensor(order, device=device)
        packed = torch.as_tensor(labels, device=device)
        for i, j in itertools.pairwise(ptr):
            yield keys[i:j], packed[offsets[i] : offsets[j]].long()


def digest(*arrays):
    h = hashlib.sha256()
    for x in arrays:
        h.update(np.ascontiguousarray(x).view(np.uint8))
    return h.hexdigest()


class StudyBank:
    """Reuse the Phase XV libraries without materialising another copy on disk."""

    def __init__(self, assets, graph_cache, development, device, packed_cache=None):
        self.device = device
        self.registry = reg = Registry.load(assets)
        self.source = reg.records()
        self.targets = TARGETS
        self.base = reg.n
        self.panel_path = Path(development)
        with np.load(development, allow_pickle=False) as f:
            self.panel = z = {k: f[k] for k in f.files}
        verify_panel(z, self.targets)
        if not np.array_equal(z["eligible"], assets.axis()[0]):
            raise ValueError("Mismatched protein axis")
        n = self.base + len(z["fold"])
        split = reg.split
        fp = torch.empty((n, 5, 256), device=device, dtype=torch.uint8)
        if packed_cache is not None:
            for p, lo, hi in zip(
                packed_cache, [0, split], [split, self.base], strict=True
            ):
                a = np.load(p, mmap_mode="r", allow_pickle=False)
                if a.shape != (hi - lo, 5, 256) or a.dtype != np.uint8:
                    raise ValueError("Wrong fingerprint bank")
                for j in range(0, len(a), 4096):
                    _store(
                        fp,
                        slice(lo + j, min(lo + j + 4096, hi)),
                        a[j : j + 4096].copy(),
                    )
        else:
            _packed_measured(assets, reg.measured, fp[:split])
            _packed_broad(assets, reg.broad, fp[split : self.base])
        _store(fp, slice(self.base, None), z["packed"])
        self.fp = fp
        self.g = torch.zeros((n, 2048), device=device, dtype=torch.float16)
        for ids, block in measured_graphs(
            assets, reg.measured, _measured_ids(reg.measured)
        ):
            _store(self.g, ids, block)
        broad = open_cache(assets, graph_cache)
        for j in range(0, len(broad), 2048):
            _store(
                self.g,
                slice(split + j, min(split + j + 2048, self.base)),
                broad[j : j + 2048].copy(),
            )
        _store(self.g, slice(self.base, None), z["graph"])
        self.text = torch.zeros(
            (split + 1 + len(z["fold"]), 768), device=device, dtype=torch.float32
        )
        _language(assets, reg.measured, self.text[:split])
        _store(self.text, slice(split + 1, None), z["language"])
        self.idx = torch.as_tensor(
            np.r_[
                np.minimum(np.arange(reg.n), split),
                np.arange(len(z["fold"])) + split + 1,
            ],
            device=device,
        )
        self.source_sign = torch.ones(n, device=device)
        self.source_sign[:split] = -1.0
        self.source_sign[self.base :] = -1.0
        self.graph_ok = self._present(self.g)
        self.text_ok = self._present(self.text)
        if self.text_ok[split]:
            raise ValueError("Broad-only records have no language input")
        self.tag = {
            "source": digest(self.source),
            "development": sha256(development),
            "graph": sha256(Path(graph_cache) / "manifest.json"),
        }
        if packed_cache is not None:
            self.tag["fingerprints"] = [sha256(x) for x in packed_cache]
        print(
            "training rows",
            reg.n,
            "graph",
            int(self.graph_ok[: reg.n].sum()),
            "language",
            int(self.text_ok[:split].sum()),
            flush=True,
        )

    def _present(self, x):
        result = torch.empty(len(x), dtype=torch.bool, device=x.device)
        for i in range(0, len(x), 4096):
            block = x[i : i + 4096]
            if not torch.isfinite(block).all():
                raise ValueError("Nonfinite vector in bank")
            result[i : i + 4096] = block.ne(0.0).any(1)
        return result

    def inputs(self, ix):
        t = self.idx[ix]
        return self.fp[ix], self.g[ix], self.graph_ok[ix], self.text[t], self.text_ok[t]

    def initialise(self, net, plan, seed):
        ids = torch.as_tensor(plan.ids, device=self.device)

        def sample(rows, n):
            if not len(rows):
                raise ValueError("No usable training embeddings")
            idx = np.random.default_rng(seed).choice(
                len(rows), size=min(n, len(rows)), replace=False
            )
            return rows[idx]

        q = sample(ids[self.graph_ok[ids]], 85000)
        mu = torch.zeros_like(net.mu)
        for part in q.split(4096):
            mu += self.g[part].float().sum(0)
        net.mu.copy_(mu / len(q))
        t = self.idx[ids]
        subset = sample(t[self.text_ok[t]], 65000)
        sd, mean = torch.std_mean(self.text[subset], dim=0)
        net.text_mean.copy_(mean)
        net.text_std.copy_(sd.clamp_min(0.0005))


def allocate(bank, which, regime):
    train, stack, held = which.roles(bank.panel["fold"])
    idx = RecordPlan(
        bank.source,
        bank.panel,
        train,
        bank.base,
        bank.targets,
        extend=regime in ("full", "adapt"),
    )
    if np.isin(idx.ids, bank.base + np.concatenate([stack, held])).any():
        raise ValueError("A reserved role entered the molecular training index")
    return idx, stack, held


def checkpoint(path, state, minimum=0):
    if shutil.disk_usage(path.parent).free < minimum:
        raise OSError("Checkpoint paused at configured free-space threshold")
    tmp = path.with_suffix(".writing")
    torch.save(state, tmp)
    tmp.replace(path)


def fit(bank, which, out, *, regime="full", initial=None, minimum=0, override=None):
    """One seeded update. Re-running resumes from the latest completed epoch."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint_path = out / "resume.pt"
    final = out / "final.pt"
    config = training_settings(which, regime)
    if override:
        config.update(override)
    if (initial is None) != (regime in ("full", "history")):
        raise ValueError("An initial checkpoint is required only for adapt/replay")
    plan, stack, held = allocate(bank, which, regime)
    seed = which.seed
    seed_state = sha256(initial) if initial is not None else None
    meta = {
        "version": 1,
        "config": config,
        "bank": bank.tag,
        "arm": which.arm,
        "regime": regime,
        "fold": int(which.key),
        "seed": int(seed),
        "initial": seed_state,
        "records": len(plan.records),
        "training": len(plan.ids),
        "extend": len(plan.new),
        "allocation": digest(plan.ids, stack, held),
        "calibration": len(stack),
        "evaluation": len(held),
    }
    spec = out / "fit.json"
    if spec.exists():
        if json.loads(spec.read_text()) != meta:
            raise ValueError(
                "Cannot reuse an existing fit directory with different settings"
            )
    else:
        with spec.open("x") as f:
            json.dump(meta, f, indent=2, sort_keys=True)
    if final.exists():
        ck = torch.load(final, weights_only=True, mmap=True, map_location="cpu")
        if ck["manifest"] != meta or ck["epoch"] != config["epochs"]:
            raise ValueError("Mismatched completed fit")
        return final

    torch.manual_seed(seed)
    device = bank.device
    net = ViewModel(config, bank.targets).to(device)
    if initial is not None:
        state = torch.load(initial, weights_only=True, mmap=True, map_location="cpu")
        if state.get("era") != "all" or state["config"]["seed"] != seed:
            raise ValueError("Expected all-era seed-matched weights")
        if any(
            state["config"][k] != config[k]
            for k in ("language", "align", "residual", "roles")
        ):
            raise ValueError("Initial molecular views differ")
        net.load_state_dict(state["state"], strict=True)
        del state
    else:
        bank.initialise(net, plan, seed)
    opt = torch.optim.AdamW(
        net.parameters(),
        lr=config["lr"],
        weight_decay=config["wd"],
        fused=device.type == "cuda",
    )
    batch = config["batch"]

    def steps(order):
        return len(order) // batch + int(len(order) % batch > 1)

    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        config["lr"],
        epochs=config["epochs"],
        steps_per_epoch=steps(plan.order(regime, seed, config)),
        pct_start=0.11,
        div_factor=9.0,
        final_div_factor=21.0,
        cycle_momentum=False,
    )
    wt = (plan.positives + 12.0) ** (-config["inv"])
    wt /= max(float(wt @ plan.positives / max(plan.positives.sum(), 1)), 1.0e-8)
    prior = torch.as_tensor(wt, device=device)
    progress = []
    start = 0
    cuda = device.type == "cuda"
    if checkpoint_path.exists():
        z = torch.load(
            checkpoint_path, weights_only=True, map_location="cpu", mmap=True
        )
        if z["manifest"] != meta:
            raise ValueError("Different checkpoint identity")
        if z["epoch"] == config["epochs"]:
            del z
            checkpoint_path.rename(final)
            return final
        net.load_state_dict(z["state"], strict=True)
        opt.load_state_dict(z["optimizer"])
        scheduler.load_state_dict(z["scheduler"])
        torch.set_rng_state(z["cpu_rng"])
        if cuda:
            torch.cuda.set_rng_state(z["cuda_rng"])
        progress = z["progress"]
        start = z["epoch"]
        del z
    print(
        out.name,
        "parameters",
        sum(p.numel() for p in net.parameters()),
        "resume",
        start,
        flush=True,
    )
    for epoch in range(start, config["epochs"]):
        begin = time.monotonic()
        if shutil.disk_usage(out).free < minimum:
            raise OSError("Training paused at configured free-space threshold")
        order = plan.order(regime, seed + 17 * epoch, config)
        loss_sum = torch.zeros((), device=device)
        net.train()
        for keys, y in plan.batches(order, device, batch):
            with torch.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=cuda
            ):
                pred, align = net(*bank.inputs(keys))
            loss = joint_loss(
                pred,
                bank.source_sign[keys],
                y,
                prior,
                config,
                float(epoch >= 0.72 * config["epochs"]),
            )
            loss += config["align"] * align
            _update(net, opt, scheduler, loss, config["gradient"])
            loss_sum += loss.detach() * len(keys)
        mean = float(loss_sum) / len(order)
        if not math.isfinite(mean):
            raise FloatingPointError("Nonfinite training loss")
        progress.append(
            {
                "epoch": epoch + 1,
                "loss": mean,
                "seconds": time.monotonic() - begin,
                "size": len(order),
            }
        )
        print(out.name, progress[-1], flush=True)
        info = {
            "config": config,
            "manifest": meta,
            "epoch": epoch + 1,
            "state": net.state_dict(),
            "progress": progress,
        }
        if epoch + 1 < config["epochs"]:
            info.update(
                optimizer=opt.state_dict(),
                scheduler=scheduler.state_dict(),
                cpu_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state() if cuda else None,
            )
        checkpoint(checkpoint_path, info, minimum=minimum)
    checkpoint_path.rename(final)
    return final


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", required=True, type=Path)
    cli.add_argument("--graph-cache", required=True, type=Path)
    cli.add_argument("--development", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--packed", nargs=2, type=Path)
    cli.add_argument(
        "--regime", choices=("full", "history", "adapt", "replay"), default="full"
    )
    cli.add_argument("--tasks", nargs="+", type=int, required=True)
    cli.add_argument(
        "--initial", type=Path, help="Directory containing ARM_SEED/final.pt"
    )
    cli.add_argument("--min-free-gib", type=float, default=0.0)
    cli.add_argument("--gpu-fraction", type=float, default=0.93)
    args = cli.parse_args()
    jobs = [Allocation.task(i) for i in args.tasks]
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(args.gpu_fraction)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    torch.set_float32_matmul_precision("high")
    bank = StudyBank(
        Assets(args.assets), args.graph_cache, args.development, device, args.packed
    )
    for job in jobs:
        initial = (
            args.initial / f"{job.arm}_{job.seed}" / "final.pt"
            if args.initial
            else None
        )
        dest = args.out / args.regime / job.name
        ckpt = fit(
            bank,
            job,
            dest,
            regime=args.regime,
            initial=initial,
            minimum=int(args.min_free_gib * 2**30),
        )
        print(job.name, sha256(ckpt), flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
