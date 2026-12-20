"""Estimate all inner candidates and one outer panel without putting the query in its own history.

Groups 0..5 hold out two folds, so both directions reuse one molecular fit.
Groups 6..9 hold a single fold and pool the three admissible inner fits.
"""

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np

from aigis.phase15.molecular.assets import sha256
from aigis.phase17.rotation import Allocation
from aigis.phase17.slates import Slate, stitched
from research.phase17.historical import load_search, original, partition
from research.phase17.residuals import read_panel, save_panel


def votes(group):
    if not 0 <= group < 10:
        raise ValueError("Unknown rotation")
    if group < 6:
        return [group]
    return [i for i in range(6) if group - 6 in Allocation.by_pair(i).pair]


def collect(sources, job, device):
    from aigis.phase17.ensemble import network

    protein = None
    if "descriptors" in sources:
        from aigis.phase17.bound import descriptors

        protein = descriptors(sources["descriptors"], sources.get("key", "global_mean"))
    return {
        name: [
            network(path, device, expected_fold=key, protein=protein)
            for key, path in family
        ]
        for name, family in files(sources, job).items()
    }


def files(sources, job):
    out = {
        name: [(None, Path(f)) for f in family]
        for name, family in sources["historical"].items()
    }
    for name, arms in sources.get("trained", {}).items():
        if name in out:
            raise ValueError(f"Duplicate expert family {name}")
        out[name] = []
        for v in arms:
            for j in votes(job):
                task = Allocation.by_pair(j, v["seed"], v["arm"])
                folder = Path(v["folder"]) / task.name
                if "variant" in v:
                    folder /= v["variant"]
                out[name].append((j, folder / "final.pt"))
    return out


def blocks(models, recipient, donors, neighbors, query, raw, device, block=192):
    from aigis.phase17.ensemble import outputs

    for j in range(0, len(query), block):
        rows = np.arange(j, min(j + block, len(query)))
        z = query[rows]
        batch = recipient.take(rows)
        y = outputs(
            models,
            batch.fp,
            raw["graph"][z],
            raw["language"][z],
            donors.eligible,
            device,
        )
        panel = stitched(batch, donors, [nbr.take(rows) for nbr in neighbors], y)
        yield rows, panel


def inner_rows(test_fold, groups):
    """Select exactly one prediction for each inner training query."""
    for i in votes(test_fold + 6):
        a, b = Allocation.by_pair(i).pair
        train = b if test_fold == a else a
        yield i, train, np.flatnonzero(groups == train)


def write_cache(
    sources,
    development,
    asset_root,
    lookups,
    out,
    job,
    device="cuda",
    min_free=0,
    *,
    relative=None,
):
    t = time.monotonic()
    directory = Path(out) / f"group{job}"
    directory.mkdir(parents=True, exist_ok=True)
    look = Path(lookups) / f"lookup_f{job}.npz"
    config = {
        "version": 1,
        "group": job,
        "panel": sha256(development),
        "lookup": sha256(look),
        "files": {
            k: [sha256(v) for _, v in vs] for k, vs in files(sources, job).items()
        },
    }
    if "descriptors" in sources:
        config["protein"] = {
            "sha256": sha256(sources["descriptors"]),
            "key": sources.get("key", "global_mean"),
        }
    if relative is not None:
        config["reference"] = relative
    spec = directory / "identity.json"
    if spec.exists():
        if json.loads(spec.read_text(encoding="utf8")) != config:
            raise ValueError("Use a separate path for different experts or folds")
    else:
        with spec.open("x", encoding="utf8") as f:
            json.dump(config, f, indent=2)
    complete = directory / "committed.json"
    if complete.exists():
        return
    old, history = original(asset_root, development)
    donors, recipient, train, query, n = partition(old, history, job)
    del old, history
    neighbors = load_search(look, train, query)
    models = collect(sources, job, device)
    with np.load(development, allow_pickle=False) as z:
        x = {k: z[k] for k in ["graph", "language"]}
        fold = z["fold"]
    counts = 0
    print("encode", job, len(donors), len(query), votes(job), flush=True)
    offset = 0
    split = [n] if job < 6 else []
    bank = []
    for j in [*split, len(query)]:
        I = np.arange(offset, j)
        offset = j
        g = int(fold[query[I[0]]])
        if not np.all(fold[query[I]] == g):
            raise ValueError("Queries span multiple evaluation folds")
        path = directory / f"fold{g}.npz"
        if not path.exists():
            if shutil.disk_usage(directory).free < min_free:
                raise OSError("Pause before the configured free-space limit")
            base = recipient.take(I)
            chunks = [a.take(I) for a in neighbors]
            raw = None
            for idx, panel in blocks(models, base, donors, chunks, query[I], x, device):
                if raw is None:
                    raw = Slate(
                        np.empty((len(I), panel.ids.shape[1]), np.int16),
                        panel.names,
                        np.empty((len(I), *panel.x.shape[1:]), np.float32),
                    )
                if raw.names != panel.names:
                    raise ValueError("Feature columns changed")
                raw.ids[idx] = panel.ids
                raw.x[idx] = panel.x
            save_panel(path, query[I], raw, relative=relative)
            del raw
        record = {
            "fold": g,
            "rows": len(I),
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
        bank.append(record)
        counts += len(I)
        print(
            "ready",
            job,
            g,
            len(I),
            path.stat().st_size,
            round(time.monotonic() - t, 1),
            flush=True,
        )
    if counts != len(query):
        raise ValueError("Missing queries")
    tmp = complete.with_suffix(".part")
    tmp.write_text(json.dumps(bank, indent=2), encoding="utf8")
    tmp.replace(complete)


def read_part(out, job, fold):
    folder = Path(out) / f"group{job}"
    file = folder / f"fold{fold}.npz"
    meta = json.loads((folder / "committed.json").read_text(encoding="utf8"))
    if not any(k["fold"] == fold and k["sha256"] == sha256(file) for k in meta):
        raise ValueError(
            f"Missing or inconsistent prediction for group {job} fold {fold}"
        )
    return read_panel(file)


def gather(out, fold, groups, training=True):
    take = (
        list(inner_rows(fold, groups))
        if training
        else [(fold + 6, fold, np.flatnonzero(groups == fold))]
    )
    n = sum(len(ids) for _, _, ids in take)
    start = 0
    buf = None
    order = np.empty(n, np.int64)
    for k, j, ids in take:
        q, a = read_part(out, k, j)
        if not np.array_equal(q, ids):
            raise ValueError("Unaligned historical panel")
        if buf is None:
            buf = Slate(
                np.empty((n, a.ids.shape[1]), np.int16),
                a.names,
                np.empty((n, *a.x.shape[1:]), np.float32),
            )
        if a.names != buf.names:
            raise ValueError("Incompatible candidate features")
        sl = slice(start, start + len(ids))
        order[sl] = q
        buf.ids[sl] = a.ids
        buf.x[sl] = a.x
        del a
        start += len(ids)
    if (
        start != n
        or len(np.unique(order)) != n
        or not np.all((groups[order] != fold) == training)
    ):
        raise ValueError("Fold roles are inconsistent")
    return order, buf


def main():
    import torch

    p = argparse.ArgumentParser(description=__doc__)
    for arg in ["assets", "development", "models", "lookups", "out"]:
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--group", type=int, nargs="+", choices=range(10), required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--reference", help="Sibling run with full cache and the same feature names"
    )
    p.add_argument("--min-free-gib", type=float, default=0.0)
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("high")
    sources = json.loads(args.models.read_text(encoding="utf-8"))
    for k in args.group:
        write_cache(
            sources,
            args.development,
            args.assets,
            args.lookups,
            args.out,
            k,
            args.device,
            args.min_free_gib * 2**30,
            relative=args.reference,
        )


if __name__ == "__main__":
    main()
