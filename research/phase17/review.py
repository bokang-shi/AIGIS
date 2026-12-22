"""Replay a fitted final review with private, outcome-free score files."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from aigis.phase17.refinement import Evidence


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def ordered_digest(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<i4", order="C").tobytes()).hexdigest()


def _read(folder, item):
    path = Path(item["file"])
    if path.is_absolute() or checksum(folder / path) != item["sha256"]:
        raise ValueError("Review file failed validation")
    with np.load(folder / path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def evidence(values):
    """Unpack the score-only panel. Field names identify the native score axis."""
    keys = ("eligible", "ids", "full_ids", "similarity")
    fields = {name: values[name] for name in keys}
    names = {
        "adapted": "attention tail recall coverage weak_margin selectivity",
        "full": "set admission weak_margin selectivity distance",
        "fusion": "active observed response weak rank selective lower",
        "pairs": "first tail",
    }
    expected = set(keys)
    for bank, suffixes in names.items():
        fields[bank] = {}
        for suffix in suffixes.split():
            name = bank + "_" + suffix
            expected.add(name)
            fields[bank][suffix] = values[name]
    if set(values) != expected:
        raise ValueError("Unexpected score fields")
    return Evidence.from_scores(**fields)


def replay(index):
    spec = json.loads(index.read_text(encoding="utf8"))
    if spec["version"] != 1 or spec["mode"] not in ("independent", "joint"):
        raise ValueError("Unknown review protocol")
    model = evidence(_read(index.parent, spec["scores"]))
    orders = _read(index.parent, spec["orders"])
    if spec["mode"] == "independent":
        if set(orders) != {"prior"}:
            raise ValueError("Independent Prediction expects only the prior order")
        out = model.independent(orders["prior"], rerank=spec.get("rerank", True))
    else:
        if "rerank" in spec:
            raise ValueError("The rerank option applies only to Independent Prediction")
        if set(orders) != {"prior", "alternative", "groups"}:
            raise ValueError("Joint Prediction requires paired orders and a library partition")
        views = _read(index.parent, spec["views"])
        if "fold" in views:
            folds = views.pop("fold")
            groups = orders["groups"]
            if folds.shape != groups.shape or folds.ndim != 1:
                raise ValueError("Missing fold membership")
            if len(np.unique(np.column_stack((groups, folds)), axis=0)) != len(np.unique(groups)):
                raise ValueError("A library crosses evaluation folds")
        if set(views) != {"packed", "graph", "language"}:
            raise ValueError("Unexpected molecular views")
        out = model.joint(
            orders["prior"], orders["alternative"], groups=orders["groups"], **views
        )
    if "expected" in spec and ordered_digest(out) != spec["expected"]:
        raise ValueError("Output differs from the reference target order")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path, help="Private review JSON with relative file paths")
    parser.add_argument("output", type=Path, help="New NPZ file for the ordered target IDs")
    args = parser.parse_args()
    order = replay(args.index)
    with args.output.open("xb") as stream:
        np.savez_compressed(stream, ids=order)
    print(json.dumps({"queries": len(order), "targets": order.shape[1], "sha256": ordered_digest(order)}))


if __name__ == "__main__":
    main()
