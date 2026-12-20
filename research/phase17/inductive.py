"""Train shared molecular-receptor programmes excluding entire recipient proteins.

The supplied trial names a disjoint set of training ligands, training receptors,
and unseen ligand/receptor pairs. Only the compact donor axis has direct heads.
Deployment for other receptors needs descriptor rows, never indices into the heads.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from aigis.phase15.molecular.assets import Assets, sha256
from aigis.phase15.molecular.evidence import measured_graphs
from aigis.phase17.refit import RecordPlan, StudyBank, digest
from aigis.phase17.rotation import Allocation
from research.phase17.train_panel import (
    ProgrammeTask,
    features,
    restore,
    settings,
    train,
)


def read_trial(filename, n_targets):
    with np.load(filename, allow_pickle=False) as raw:
        z = {
            k: raw[k]
            for k in ("rows", "query", "recipients", "reference", "truth", "assays")
        }
    # The private preparation step enforces molecular and document disjointness.
    rec = z["rows"]
    if rec.ndim != 2 or rec.shape[1] != 4 or not len(rec) or rec.dtype.kind not in "iu":
        raise ValueError(
            "Training rows must contain ligand, endpoint, target, binary activity"
        )
    if (
        rec.min() < 0
        or rec[:, 2].max() >= n_targets
        or not np.isin(rec[:, [1, 3]], [0, 1]).all()
    ):
        raise ValueError("Out-of-range training codes")
    if not np.array_equal(rec[:, 0], np.sort(rec[:, 0])):
        raise ValueError("Group training observations by ligand")
    for key in ("query", "reference", "recipients"):
        x = z[key]
        if (
            x.ndim != 1
            or len(x) == 0
            or x.dtype.kind not in "iu"
            or x.min() < 0
            or not np.array_equal(np.unique(x), x)
        ):
            raise ValueError("Supply increasing unique axis IDs for " + key)
    if (
        np.intersect1d(z["query"], rec[:, 0]).size
        or np.intersect1d(z["recipients"], rec[:, 2]).size
    ):
        raise ValueError("Withhold both test ligands and test proteins")
    if (
        z["recipients"][-1] >= n_targets
        or not np.isin(np.r_[rec[:, 0], z["query"]], z["reference"]).all()
    ):
        raise ValueError("Unrecognised input features")
    a = z["assays"]
    if (
        a.ndim != 2
        or a.shape[1] != 3
        or not np.isin(a[:, 0], z["query"]).all()
        or not np.isin(a[:, 1], z["recipients"]).all()
        or not np.isin(a[:, 2], [0, 1]).all()
    ):
        raise ValueError("Scoring evidence uses different ligands or receptors")
    if not np.array_equal(
        z["truth"], np.unique(a[a[:, 2] == 1, :2], axis=0)
    ) or not len(z["truth"]):
        raise ValueError("Measured positives disagree")
    return z


def training_plan(x):
    training = x["rows"].astype("i8", copy=True)
    donors = np.unique(training[:, 2])
    training[:, 0] = np.searchsorted(x["reference"], training[:, 0])
    training[:, 2] = np.searchsorted(donors, training[:, 2])
    empty = {
        "records": np.empty((0, 4), dtype="i8"),
        "fold": np.zeros(len(x["reference"]), dtype="i4"),
    }
    plan = RecordPlan(
        training, empty, np.empty(0, dtype="i8"), 0, len(donors), extend=False
    )
    return donors, plan


def measured_rows(assets, ref, packed, device):
    with np.load(assets.mol / "mapping.npz", allow_pickle=False) as x:
        cross = {k: x[k] for k in ("cidx", "pat", "raw", "graph", "language")}
    n = len(cross["raw"])
    if not np.isin(ref[ref < n], cross["cidx"]).all():
        raise ValueError(
            "A historical molecule lacks the required endpoint feature mapping"
        )
    if ref[-1] >= n + len(cross["pat"]) or len(packed) != n + len(cross["pat"]):
        raise ValueError("Bad historical ligand indexing")
    graph = torch.empty((len(ref), 2048), device=device)
    lang = torch.empty((len(ref), 768), device=device)
    fp = torch.empty((len(ref), 5, 256), dtype=torch.uint8, device=device)
    seen = np.zeros(len(ref), bool)
    for ids, z in measured_graphs(assets, cross, ref):
        back = np.searchsorted(ref, ids)
        if not np.array_equal(ref[back], ids) or seen[back].any():
            raise ValueError("Repeated historical graph")
        seen[back] = True
        graph[torch.as_tensor(back, device=device)] = torch.as_tensor(
            z, device=device, dtype=torch.float32
        )
    if not seen.all():
        raise ValueError("Missing historical graph")
    cut = np.searchsorted(ref, n)
    src = np.load(
        assets.language / "extension/layer11.npy", mmap_mode="r", allow_pickle=False
    )
    for start in range(0, cut, 2048):
        sl = slice(start, min(start + 2048, cut))
        take = np.searchsorted(cross["cidx"], ref[sl])
        lang[sl] = torch.as_tensor(
            src[cross["language"][take]], device=device, dtype=torch.float32
        )
    del src
    blocks = cross["pat"][ref[cut:] - n]
    for first in np.unique(blocks // 2048) * 2048:
        dest = np.flatnonzero((blocks // 2048) * 2048 == first)
        ix = blocks[dest] - first
        with np.load(assets.vectors / f"{first:06d}.npz", allow_pickle=False) as part:
            if not np.array_equal(part["index"][ix], blocks[dest]):
                raise ValueError("Incorrect language row")
            lang[torch.as_tensor(dest + cut, device=device)] = torch.as_tensor(
                part["language"][ix], dtype=torch.float32, device=device
            )
    for start in range(0, len(ref), 2048):
        sl = slice(start, start + 2048)
        fp[sl] = torch.as_tensor(packed[ref[sl]], device=device)
    return fp, graph, lang


class InputBank:
    """This bank never loads other proteins' fitted labels, parameters or scores."""

    def __init__(self, fp, graph, lang):
        self.device = fp.device
        self.fp, self.g, self.text = fp, graph, lang
        self.graph_ok = StudyBank._present(self, graph)
        self.text_ok = StudyBank._present(self, lang)
        self.idx = torch.arange(len(fp), device=self.device)
        self.source_sign = torch.zeros(len(fp), device=self.device)

    inputs = StudyBank.inputs
    initialise = StudyBank.initialise


def task(bank, z, values, key):
    donors, plan = training_plan(z)
    if len(bank.fp) != len(z["reference"]):
        raise ValueError("Incorrect number of historical molecule rows")
    proteins = torch.tensor(values[donors], device=bank.device)
    target = ProgrammeTask(
        bank,
        plan,
        proteins,
        {"restricted_axis": True, "source": key, "axis": digest(donors)},
    )
    return donors, target


def report(x, orders, query, assay_preds):
    true = x["truth"]
    n = len(x["query"])
    a = np.searchsorted(x["query"], true[:, 0])
    counts = np.bincount(a, minlength=n)
    key = int(x["recipients"][-1]) + 1
    relevant = a * key + true[:, 1]
    stats = {}
    for k, z in orders.items():
        hit = np.isin(np.arange(n)[:, None] * key + z, relevant)
        ap = np.sum(
            hit * hit.cumsum(1) / np.arange(1, z.shape[1] + 1), 1
        ) / counts.clip(min=1)
        stats[k] = {
            "map10": float(ap[counts > 0].mean()),
            "hit1": float(hit[counts > 0, 0].mean()),
            "hits": int(hit.sum()),
            "recall": float((hit.sum(1) / counts.clip(min=1))[counts > 0].mean()),
            "positive_queries": int((counts > 0).sum()),
            "unique_targets": len(np.unique(z)),
        }
    if not np.array_equal(query, x["query"]) or any(
        not np.isfinite(v).all() for v in assay_preds.values()
    ):
        raise ValueError("Incomplete assessment")
    return stats


@torch.no_grad()
def evaluate(net, bank, z, features, folder, chunk=320):
    use = z["recipients"]
    subjects = z["query"]
    row = np.searchsorted(z["reference"], subjects)
    hold = torch.as_tensor(features[use], device=bank.device)
    if len(use) < 10:
        raise ValueError("Need at least 10 held-out receptors for the top-10 task")
    q, t, _truth = z["assays"].T
    request = np.searchsorted(subjects, q)
    t = np.searchsorted(use, t)
    metrics = ("active", "observed", "response", "discount", "expected", "adjusted")
    result = {name: np.empty((len(subjects), 10), "i4") for name in metrics}
    pairs = {name: np.empty(len(q), "f") for name in metrics}
    net.eval()
    for lo in range(0, len(row), chunk):
        sl = slice(lo, lo + chunk)
        idx = torch.as_tensor(row[sl], device=bank.device)
        with torch.autocast(
            device_type=bank.device.type,
            enabled=bank.device.type == "cuda",
            dtype=torch.bfloat16,
        ):
            x = bank.inputs(idx)
            common, _, _, _, tokens, mask, _ = net.encode_views(*x)
            p = net.programme(common, tokens, mask, hold)
        a, o, r = p.marginal()[:, :3].float().unbind(1)
        share = p.expected_share().float()
        values = (
            a,
            o,
            r,
            a + torch.nn.functional.logsigmoid(r),
            share,
            0.57 * a + 0.43 * (o + torch.nn.functional.logsigmoid(r)),
        )
        target = (request >= lo) & (request < lo + len(idx))
        for k, score in zip(metrics, values, strict=True):
            data = score.cpu().numpy()
            col = np.argpartition(-data, 9, axis=1)[:, :10]
            rank = np.argsort(-np.take_along_axis(data, col, 1), axis=1)
            result[k][sl] = use[np.take_along_axis(col, rank, 1)]
            pairs[k][target] = data[request[target] - lo, t[target]]
    stats = report(z, result, subjects, pairs)
    folder = Path(folder)
    tmp = folder / "predict.writing"
    with tmp.open("wb") as f:
        np.savez_compressed(
            f,
            query=subjects,
            recipients=use,
            **result,
            **{"pair_" + k: v for k, v in pairs.items()},
        )
    tmp.replace(folder / "predictions.npz")
    path = folder / "evaluation.json"
    tmp = path.with_suffix(".writing")
    tmp.write_text(json.dumps(stats, indent=2), encoding="utf8")
    tmp.replace(path)
    return stats


def run_trial(
    bank, z, descriptor, identity, path, alloc, variants, epochs, batch, min_free
):
    donors, work = task(bank, z, descriptor, identity)
    for name in variants:
        c = settings(name, alloc, epochs=epochs, batch=batch)
        home = Path(path) / str(alloc.seed) / name
        cfg = home / "evaluation.json"
        if cfg.exists():
            info = json.loads((home / "fit.json").read_text(encoding="utf8"))
            if (
                info["config"] != c
                or info["inputs"] != work.metadata
                or info["features"] != digest(descriptor[donors])
            ):
                raise ValueError(
                    "Existing recipient fit used a different configuration"
                )
            if (home / "predictions.npz").exists() and (home / "final.pt").exists():
                print("completed", cfg, flush=True)
                continue
        checkpoint = train(work, c, home, minimum=min_free)
        model, _ = restore(checkpoint, descriptor[donors], bank.device)
        stats = evaluate(model, bank, z, descriptor, home)
        print(name, stats["active"], flush=True)
        del model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for f in ["assets", "trial", "descriptors", "out", "packed"]:
        p.add_argument("--" + f, type=Path, required=True)
    p.add_argument("--key", default="global_mean")
    p.add_argument("--seed", type=int, default=6523)
    p.add_argument("--variants", nargs="+", default=["joint"])
    p.add_argument("--epochs", type=int, default=11)
    p.add_argument("--batch", type=int, default=480)
    p.add_argument("--min-free-gib", type=float, default=0.0)
    p.add_argument("--gpu-fraction", type=float, default=0.9)
    a = p.parse_args()
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(a.gpu_fraction)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    torch.set_float32_matmul_precision("high")
    desc = features(a.descriptors, a.key)
    x = read_trial(a.trial, len(desc))
    source = {"file": sha256(a.trial), "library": sha256(a.packed)}
    packed = np.load(a.packed, mmap_mode="r", allow_pickle=False)
    bank = InputBank(*measured_rows(Assets(a.assets), x["reference"], packed, device))
    alloc = Allocation.by_pair(0, a.seed, "views")
    run_trial(
        bank,
        x,
        desc,
        source,
        a.out,
        alloc,
        a.variants,
        a.epochs,
        a.batch,
        int(a.min_free_gib * 2**30),
    )


if __name__ == "__main__":
    main()
