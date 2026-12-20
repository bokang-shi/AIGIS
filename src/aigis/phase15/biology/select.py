"""Recover the frozen receptor gate from the private unrounded development search."""

from __future__ import annotations

import argparse
import csv
from itertools import product
import json
from pathlib import Path

import numpy as np

from ._resources import fitted


def alternatives():
    """Enumerate the original development grid in its archived order."""
    yield {"member": {}, "order": {}}
    positive = (
        "power",
        "clear",
        "extreme",
        "cautious",
        "precise",
        "convincing",
        "close",
    )
    negative = (
        "reliable_weak",
        "selective_weak",
        "recent_weak",
        "conservative",
        "contrary",
    )
    tail = (None, "sure_leaf", "strong_leaf", "clear_leaf")
    for p, n, j in product(positive, negative, tail):
        for a, w, g in product((0.45, 0.85, 1.4), (0.4, 0.85, 1.4), (0.0, 0.14, 0.28)):
            member = {p: a, n: -w}
            if j is not None:
                member[j] = 0.65
            yield {"member": member, "order": {"sure": g} if g else {}}


def select_index(metrics):
    """Constrained utility on changes relative to the uncorrected predictor in row zero."""

    def delta(key):
        values = np.asarray(metrics[key], np.float64)
        if not np.isfinite(values).all():
            raise ValueError(f"Missing or nonfinite selection statistic {key}.")
        return values - values[0]

    utility = (
        0.35 * delta("ap")
        + 0.65 * delta("totalAP")
        + 0.20 * delta("totalR")
        + 0.10 * delta("totalH")
        + 0.03 * delta("s")
        + 0.14 * delta("pref")
        - 0.04 * delta("w")
        + 0.55 * delta("group_ap")
    )
    safe = (
        (delta("pref") >= -0.0001)
        & (delta("weak") < 0.1)
        & (delta("group_ap") > -0.00001)
        & (delta("s") >= -0.001)
        & (delta("totalH") >= -0.0002)
    )
    return int(np.argmax(np.where(safe, utility, -np.inf)))


def select_policy(grid, anchor):
    with Path(grid).open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    choices = list(alternatives())
    if len(rows) != len(choices) or any(
        int(row["i"]) != i for i, row in enumerate(rows)
    ):
        raise ValueError(
            "Expected the full development grid, beginning with the anchor in row zero."
        )
    metrics = {name: [row[name] for row in rows] for name in rows[0]}
    index = select_index(metrics)
    # Only the protein kernel and donor settings come from the ungated anchor.
    base = {k: anchor[k] for k in ("mix", "reg", "power", "slope", "rank_power", "k")}
    return index, {**base, **choices[index]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--grid", type=Path, required=True, help="Original development-grid TSV."
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="A new private JSON file, outside the immutable reference.",
    )
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    if not args.output and not args.verify:
        parser.error("Specify --verify or --output.")
    directory = fitted(args.root)
    anchor = json.loads(
        (directory / "finalchoice_precise_functional.json").read_text(encoding="utf-8")
    )["anchor"]
    ix, selected = select_policy(args.grid, anchor)
    source = directory / "frozen_offsets.json"
    if args.verify:
        if selected != json.loads(source.read_text(encoding="utf-8")):
            raise ValueError("Selected policy differs from the locked policy.")
        print(f"Verified exact policy from development grid row {ix}.")
    if args.output:
        if args.output.resolve() == source.resolve():
            raise FileExistsError("Use a separate staging path for a derived policy.")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(selected, f, indent=2)


if __name__ == "__main__":
    main()
