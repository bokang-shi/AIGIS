"""Reproduce six original development rankings using only authorised private forecasts."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
LATER = 18324
TOTAL = 21856


def verify_file(path, expected):
    with path.open("rb") as h:
        if hashlib.file_digest(h, "sha256").hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {path.name}")


def sources():
    source = json.loads((HERE / "config/source.json").read_bytes())
    for name, digest in source.items():
        file = HERE / name
        if not file.resolve().is_relative_to(HERE):
            raise ValueError("Unsafe source entry.")
        verify_file(file, digest)
        if file.suffix == ".py":
            compile(file.read_bytes(), name, "exec")
    print("Verified", len(source), "research source and manifest files.")


def reproduce(bank, root):
    import numpy as np

    plan = json.loads((HERE / "config/original.json").read_bytes())
    verify_file(bank, plan["benchmark_sha256"])
    for name, digest in plan["input_sha256"].items():
        verify_file(root / name, digest)
    with np.load(bank, allow_pickle=False) as f:
        q, eligible, pos, neg, fold = (f[k] for k in ("q", "ok", "pos", "neg", "fold"))
    np.testing.assert_array_equal(q, np.arange(TOTAL))
    if len(eligible) != 2637 or eligible.sum() != 2117 or np.intersect1d(pos, neg).size:
        raise ValueError("Wrong target space or overlapping labels.")
    labels = np.zeros((TOTAL, len(eligible)), dtype="i1")
    labels.flat[pos], labels.flat[neg] = 1, -1
    counts = (labels == 1).sum(1)
    valid = counts > 0
    if valid.sum() != 18164:
        raise ValueError("Positive-universe drift.")
    with np.load(root / "independent/widereg/live/cpu.npz") as f:
        orders = {k: f[k] for k in plan["independent"]}
    with np.load(root / "joint/ballot/early.npz") as f:
        earlier = f["listed"]
    with np.load(root / "joint/ballot/later.npz") as f:
        later = f["full__former_three"]
        np.testing.assert_array_equal(f["full__q"], np.arange(LATER))
    for name in plan["joint"]:
        order = np.concatenate([later, earlier])
        for k in range(4):
            rows = np.flatnonzero(fold[:LATER] == k)
            with np.load(root / f"joint/ballot_renewal/paired/part{k}.npz") as f:
                index = f[name + "_i"]
                order[rows[index]] = f[name + "_v"]
        orders[name] = order
    for name, x in orders.items():
        ref = plan["independent"].get(name) or plan["joint"][name]
        if (x.shape != (TOTAL, 10) or x.dtype.kind not in "iu"
                or x.min() < 0 or x.max() >= len(eligible) or not eligible[x].all()
                or (np.diff(np.sort(x, axis=1), axis=1) == 0).any()):
            raise ValueError(f"Ineligible or repeated target for {name}.")
        ordered = hashlib.sha256(x.astype("<i2").tobytes()).hexdigest()
        if ordered != ref["order_sha256"]:
            raise ValueError(f"Order hash mismatch for {name}.")
        y = labels[q[:, None], x]
        hit = y == 1
        precision = hit.cumsum(1) / np.arange(1., 11.)
        ap = (hit * precision).sum(1) / counts.clip(1)
        numeric = [ap[valid].mean(), hit[:, 0].sum(), (y[:, 0] < 0).sum(),
                   hit.sum(), (y < 0).sum()]
        expected = [ref[k] for k in ("map10", "active_first", "weak_first", "active", "weak")]
        np.testing.assert_allclose(numeric, expected, atol=1e-12, rtol=0)
        print(f"{name:<32} {numeric[0]:.9f}", *(int(v) for v in numeric[1:]))
    np.testing.assert_array_equal(orders["registered_dominance"][:, :5],
                                  orders["registered_dominance_admitted"][:, :5])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, help="Authorised original development bank file.")
    parser.add_argument("--results", type=Path, help="Authorised Phase XIX results directory.")
    opt = parser.parse_args()
    if bool(opt.benchmark) != bool(opt.results):
        parser.error("Supply both private paths together.")
    sources()
    if opt.results:
        reproduce(opt.benchmark, opt.results)


if __name__ == "__main__":
    main()
