"""Replay a ranker layer on its training folds using saved checkpoints.

Each replay works on temporary checkpoint copies. Nothing is installed into
the model root. Select a separate scratch directory with --scratch if needed.
"""

import argparse
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

from aigis.phase15 import resources, train


def names(stage, arm):
    if stage in ("dense", "graph"):
        return Path("open") / stage, f"{arm}_" + "{}.lgb", f"{arm}.npz"
    if stage == "source":
        return Path("heads"), "source_{}.lgb", "source.npz"
    if stage == "setnet":
        return Path(stage) / arm, "fold_{}.pt", "out.npz"
    if stage in train.NEURAL:
        return Path(stage) / arm, "fold{}.pt", "pred.npz"
    prefix = Path("decision/stacked") if stage == "decision" else Path(stage)
    return prefix / arm, "fold{}.lgb", "delta.npz" if stage == "compete" else "pred.npz"


def compare(replay, expected, atol):
    errors = {}
    with (
        np.load(replay, allow_pickle=False) as a,
        np.load(expected, allow_pickle=False) as b,
    ):
        if set(a.files) != set(b.files) or not a.files:
            raise ValueError(f"Output labels changed in {expected.name}")
        for key in b.files:
            x, y = a[key], b[key]
            if (
                x.shape != y.shape
                or not np.isfinite(x).all()
                or not np.isfinite(y).all()
            ):
                raise ValueError(f"Invalid field {key} in {expected.name}")
            if y.dtype.kind in "iu":
                np.testing.assert_array_equal(x, y)
            else:
                np.testing.assert_allclose(x, y, atol=atol, rtol=0, equal_nan=False)
            errors[key] = float(np.max(np.abs(x.astype(float) - y)))
    return errors


def replay(root, stage, arms, tmp, atol):
    archive = root / "phase15_2026-12-19" / "fusion"
    pairs = {}
    subdir = dict(source="heads", dense="open", graph="open").get(stage, stage)
    for arm in arms:
        rel, pattern, scores = names(stage, arm)
        folder = tmp / rel
        folder.mkdir(parents=True, exist_ok=True)
        for fold in range(4):
            filename = pattern.format(fold)
            shutil.copyfile(archive / rel / filename, folder / filename)
        pairs[arm] = (folder / scores, archive / rel / scores)
    with threadpool_limits(1):
        train.run(stage, arms, tmp / subdir)
    for arm, paths in pairs.items():
        diffs = compare(*paths, atol)
        print(
            json.dumps(dict(stage=stage, arm=arm, max_absolute_error=diffs)), flush=True
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=train.THREADS)
    parser.add_argument("--arm", action="append")
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--atol", type=float, default=1e-5)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    os.environ["AIGIS_ROOT"] = str(root)
    os.environ["NT15"] = str(train.THREADS[args.stage])
    version = "2.4.6" if args.stage in train.NEURAL else "1.26.4"
    if np.__version__ != version:
        parser.error(f"Replay {args.stage} with NumPy {version}")
    allowed = resources.config("policies")["rank_stack"][args.stage]
    arms = list(dict.fromkeys(args.arm)) if args.arm else allowed
    if not set(arms) <= set(allowed) or not np.isfinite(args.atol) or args.atol < 0:
        parser.error(f"Use a non-negative tolerance and select heads from {allowed}")
    if args.scratch and args.scratch.resolve().is_relative_to(root):
        parser.error("Use scratch space outside the resource tree")
    with TemporaryDirectory(dir=args.scratch, prefix="aigis-check-") as folder:
        replay(root, args.stage, arms, Path(folder), args.atol)


if __name__ == "__main__":
    main()
