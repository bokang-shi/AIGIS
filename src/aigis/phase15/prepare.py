"""Prepare the source-head class offsets from development fold assignments."""

from pathlib import Path


def source_prior(root):
    import numpy as np
    import pandas as pd

    root = Path(root)
    path = root / "phase13_2026-12-18/competition/outputs/sets/23.tsv"
    fusion = root / "phase14_2026-12-19/fusion"
    with np.load(fusion / "oof_series.npz", allow_pickle=False) as f:
        folds = f["folds"]
    with np.load(fusion / "general34.npz", allow_pickle=False) as f:
        n_early = len(f["ids"])
    source = pd.read_table(path, usecols=["q", "source"])
    if (len(source), n_early) != (18324, 3532) or not np.array_equal(
        source.q, np.arange(len(source))
    ):
        raise ValueError("Unexpected development row order")
    codes = source.source.map({"late": 0, "article": 1})
    if codes.isna().any() or set(folds) != {0, 1, 2, 3}:
        raise ValueError("Unexpected origin or fold")
    cls = np.r_[codes.to_numpy(dtype=int), np.full(n_early, 2)]
    if cls.shape != folds.shape:
        raise ValueError("Source prior length mismatch")
    return np.array([np.log(np.bincount(cls[folds != j])) for j in range(4)])


def main():
    import argparse
    import numpy as np

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    value = source_prior(args.root)
    with args.output.open("xb") as stream:
        np.save(stream, value, allow_pickle=False)
    print(args.output)


if __name__ == "__main__":
    main()
