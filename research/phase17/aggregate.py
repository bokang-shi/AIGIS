"""Aggregate strictly grouped development rankings produced by phase17.layers.

Collapse repeated records per (query, protein, outcome) across quantitative
endpoints. Active and measured-weak evidence remain separately countable.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def hash_file(file):
    with Path(file).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def labels(records, n, eligible):
    r = np.asarray(records)
    if r.ndim != 2 or r.shape[1] != 4 or not np.issubdtype(r.dtype, np.integer):
        raise ValueError("Expected integer query, endpoint, protein, active rows")
    z = np.asarray(eligible)
    if z.ndim != 1 or z.dtype.kind != "b":
        raise ValueError("Bad eligibility mask")
    ok = (r[:, 0] >= 0) & (r[:, 0] < n) & (r[:, 2] >= 0) & (r[:, 2] < len(z))
    if not ok.all() or not np.isin(r[:, 3], [0, 1]).all():
        raise ValueError("Record outside the development panel")
    key = r[:, 0].astype(np.int64) * len(z) + r[:, 2]
    return tuple(np.unique(key[(r[:, 3] == i) & z[r[:, 2]]]) for i in [1, 0])


def measure(order, positive, weak, n_targets):
    order = np.asarray(order)
    if order.ndim != 2 or order.shape[1] != 10 or order.dtype.kind not in "iu":
        raise ValueError("Expected ten recommendations per query")
    if np.any((order < 0) | (order >= n_targets)) or np.any(
        np.diff(np.sort(order, axis=1), axis=1) == 0
    ):
        raise ValueError("Invalid, repeated or missing protein")
    idx = np.arange(len(order), dtype=np.int64)[:, None] * n_targets + order
    active = np.isin(idx, positive)
    count = np.bincount(positive // n_targets, minlength=len(idx))
    valid = count > 0
    if not np.any(valid):
        raise ValueError("No positive labels")
    precision = np.cumsum(active, axis=1) / np.arange(1, 11)
    return {
        "queries": len(order),
        "positive_queries": int(valid.sum()),
        "positive_records": len(positive),
        "weak_records": len(weak),
        "hits": int(active.sum()),
        "weak": int(np.isin(idx, weak).sum()),
        "hit1": float(active[valid, 0].mean()),
        "map10": float(((precision * active).sum(1)[valid] / count[valid]).mean()),
        "recall10": float((active.sum(1)[valid] / count[valid]).mean()),
    }


def collect(panel, folder, name, *, policy="independent", seed=4187):
    folder = Path(folder)
    with np.load(panel, allow_pickle=False) as z:
        fold, groups, records, eligible = (
            z[k] for k in ("fold", "group", "records", "eligible")
        )
    if not np.array_equal(np.unique(fold), np.arange(4)) or (
        len(np.unique(np.column_stack((fold, groups)), axis=0))
        != len(np.unique(groups))
    ):
        raise ValueError("Inconsistent development groups")
    digest = hash_file(panel)
    labels0 = labels(records, len(fold), eligible)
    orders = {
        key: np.full((len(fold), 10), -1, dtype=np.int32) for key in ["before", "top"]
    }
    checks = {}
    shared = {}
    for i in range(4):
        root = folder / f"fold{i}" / f"{name}_{seed}"
        settings = json.loads((root / "settings.json").read_text(encoding="utf8"))
        if (
            settings["fold"] != i
            or settings["params"]["ablation"] != name
            or settings["params"]["seed"] != seed
        ):
            raise ValueError("Downstream model configuration changed")
        if str(i + 6) not in settings["inputs"]:
            raise ValueError("Missing outer evaluation panel")
        for key, identity in settings["inputs"].items():
            if (
                identity["panel"] != digest
                or shared.setdefault(key, identity) != identity
            ):
                raise ValueError("Mixed panel identities")
        path = root / f"{policy}_dose.npz"
        with np.load(path, allow_pickle=False) as z:
            q = z["query"]
            if not np.array_equal(np.sort(q), np.flatnonzero(fold == i)):
                raise ValueError("Incomplete or contaminated outer fold")
            for key, order in orders.items():
                arr = z[key]
                if (
                    arr.dtype.kind not in "iu"
                    or arr.shape != (len(q), 10)
                    or np.any((arr < 0) | (arr >= len(eligible)))
                    or not eligible[arr].all()
                ):
                    raise ValueError("Invalid predicted protein")
                order[q] = arr
            if not np.array_equal(
                np.sort(z["top"], axis=1), np.sort(z["before"], axis=1)
            ):
                raise ValueError("Dose correction changed list membership")
        checks[str(i)] = hash_file(path)
    return dict(
        arm=name,
        seed=seed,
        policy=policy,
        panel=digest,
        output_hashes=checks,
        **{k: measure(v, *labels0, len(eligible)) for k, v in orders.items()},
    )


def write_once(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        if json.loads(path.read_text(encoding="utf8")) != data:
            raise ValueError(f"Different result exists at {path.name}")
        return
    temp = path.with_suffix(".assembling")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")
    temp.rename(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--development", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--layers", type=Path, required=True)
    p.add_argument("--ablations", nargs="+", default=["all"])
    p.add_argument("--seed", type=int, default=4187)
    a = p.parse_args()
    data = [collect(a.development, a.layers, name, seed=a.seed) for name in a.ablations]
    write_once(a.out, data)
    for row in data:
        print(row["arm"], row["top"], flush=True)


if __name__ == "__main__":
    main()
