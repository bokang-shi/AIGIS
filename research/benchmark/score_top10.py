"""Score saved top tens with a private active-label CSR matrix.

Each matrix must already use the identical rows and protein axis.
A sparse matrix stores known actives. Missing entries are retrieval misses.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def score(ranking, active):
    ranks = np.asarray(ranking)
    labels = active.tocsr(copy=True)
    labels.sum_duplicates()
    labels.eliminate_zeros()
    if (
        ranks.ndim != 2
        or ranks.shape != (labels.shape[0], 10)
        or ranks.dtype.kind not in "iu"
    ):
        raise ValueError("Expected one row of ten integer IDs per label row")
    if (
        (ranks < 0).any()
        or (ranks >= labels.shape[1]).any()
        or (np.diff(np.sort(ranks, axis=1), axis=1) == 0).any()
    ):
        raise ValueError(
            "Target IDs must be unique within a row, zero based and in range"
        )
    if not (labels.data == 1).all():
        raise ValueError("Supply a binary matrix of active interactions only")
    relevant = np.diff(labels.indptr)
    take = relevant > 0
    if not take.any():
        raise ValueError("No rows with recorded active targets")
    # SciPy versions differ in whether a fancy index returns a sparse array.
    # Materialise only the ten submitted coordinates per active-bearing row.
    positions = np.flatnonzero(take)
    found = labels[np.repeat(positions, 10), ranks[take].reshape(-1)]
    if hasattr(found, "toarray"):
        found = found.toarray()
    hits = np.asarray(found, dtype=bool).reshape(len(positions), 10)
    precision = hits.cumsum(axis=1) / np.arange(1, 11)
    ap = (hits * precision).sum(1) / relevant[take]
    return dict(
        queries=len(ranks),
        active_queries=int(take.sum()),
        associations=int(relevant.sum()),
        recovered=int(hits.sum()),
        MAP10=float(ap.mean()),
        Hit1=float(hits[:, 0].mean()),
        Recall10=float((hits.sum(1) / relevant[take]).mean()),
    )


def main():
    from scipy.sparse import load_npz

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "rankings",
        type=Path,
        help="N x 10 NumPy array (.npy) of zero-based protein indices",
    )
    parser.add_argument(
        "active",
        type=Path,
        help="SciPy sparse .npz of binary active labels in the same order",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            score(np.load(args.rankings, allow_pickle=False), load_npz(args.active)),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
