"""Rebuild the two ranking stages for the first archived ChEMBL 36 public block.

Uses previously calculated molecular encodings, nearest ligands and expert
proposals. No query labels are loaded. Requires the separate public replay
cache. The historical folder label 'blind' denotes the scored public batch.
"""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--n", type=int, default=448)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    if not 1 <= args.n <= 448:
        parser.error("This parity check covers up to 448 queries")
    root = args.root.resolve(strict=True)
    os.environ["AIGIS_ROOT"] = str(root)
    from aigis.phase15._stack.cascade import CandidateStack, RankStack
    from aigis.phase15._stack._location import OUTPUTS, PH14, PH15
    from aigis.phase15._stack.space14 import read
    from aigis.phase15.molecular import Molecular
    from aigis.phase15.predictor import stable_ten

    n = args.n
    k = PH15 / "fusion"
    mo = Molecular(root, "blind", device="cuda:0")
    z = read(k / "transfer/q000000.npz", ["idx", "q", "t", "head"])
    sel = z["idx"][:n]

    def take(directory, column):
        blocks = []
        for i in range(0, int(sel.max()) + 1, 1024):
            with np.load(directory / f"{i:06d}.npz", allow_pickle=False) as h:
                blocks.append(h[column])
        return np.ascontiguousarray(np.concatenate(blocks)[sel])

    five = take(OUTPUTS / "ppb36/features", "five")
    hits = {}
    for bank in ("B", "C", "P23", "M", "W"):
        span = (
            (slice(192, None) if bank == "M" else slice(192))
            if bank in ("M", "W")
            else slice(None)
        )
        folder = (
            OUTPUTS / "breadth/hits/time"
            if bank in ("M", "W")
            else OUTPUTS / ("ppb36/hits_" + bank)
        )
        hits[bank] = tuple(
            np.ascontiguousarray(take(folder, name)[:, span], dtype=dt)
            for name, dt in (("index", "i4"), ("sim", "f"))
        )
    m = {key: x[:n] for key, x in read(PH14 / "fusion/external_inputs.npz").items()}
    stop = np.searchsorted(z["q"], n)
    q, t, head = (z[col][:stop] for col in ("q", "t", "head"))
    first = read(k / "transfer/first/000000.npz")
    truth = {
        key: x[
            : n
            if key == "src"
            else stop
            if key.startswith(("net_", "H_"))
            else (head <= 5).sum()
        ]
        for key, x in first.items()
        if key not in ("start", "stop")
    }
    bio = np.load(PH15 / "biological/public_offsets.npy", mmap_mode="r")[: len(t)]
    stage = CandidateStack(args.threads)
    coords = stage.propose(five, m, SimpleNamespace(novel=mo.novel[:n]))
    for reference, fresh in zip(
        (q, t, head, bio), (*coords[:3], coords[-1]), strict=True
    ):
        np.testing.assert_array_equal(reference, fresh)
    data, ev = stage.first(five, m, hits, mo, coords)
    worst = max(float(abs(a - data[key]).max()) for key, a in truth.items())
    del stage
    packet, prepair = RankStack(args.threads).rank(m, q, t, head, data, ev, bio, mo)
    result = dict(queries=n, candidates=len(t), max_first_pass_difference=worst)
    for name, out in (("leader", packet[-1]["leader"]), ("no_pair", prepair)):
        got = stable_ten(q, t, *out)[0]
        ref = read(k / ("locked/" + name + ".npz"), ["order"])["order"][:n]
        result[name] = dict(
            positions_equal=int((got == ref).sum()),
            perfect_rows=int(np.all(got == ref, axis=1).sum()),
        )
        np.testing.assert_array_equal(got, ref)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
