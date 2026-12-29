"""Check public source pins or reproduce grouped development scores without model execution."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def require(condition, problem):
    if not condition:
        raise ValueError(problem)


def config(name):
    return json.loads((ROOT / name).read_text(encoding="utf8"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify():
    files = config("evidence/source.json")["files"]
    builds = config("config/runtime.json")
    for name, signature in files.items():
        target = (ROOT / name).resolve()
        require(ROOT in target.parents and sha(target) == signature, name)
        if target.suffix == ".py":
            compile(target.read_bytes(), name, "exec")
    for item in builds["source_dependencies"].values():
        for name, signature in item.items():
            require(signature == files.get(name), name)
    for name, launcher in builds["launchers"].items():
        require(files.get(name) == launcher["template_sha256"], name)
        if launcher["sealed_release"]:
            require(launcher["sealed_release"] in (ROOT / name).read_text(), name)
    f = config("config/fixed.json")
    results = {row["name"]: row for row in f["rows"]}
    for k in ("best", "balanced", "production"):
        require(f[k] in results, k)
    require(f["earlier_rows"] + f["later_rows"] == f["queries"], "Cohort sizes")
    require(len(config("evidence/aggregate.json")) == 7, "Missing study tables")
    print(f"Verified {len(files)} source files and launcher templates")


def replay(bank, workstation):
    import numpy as np

    spec = config("config/fixed.json")
    manifest = config("config/artifacts.json")["files"]

    def verified(name):
        root, relative = name.split("/", 1)
        path = (bank if root == "benchmark" else workstation) / relative
        require(path.stat().st_size == manifest[name]["bytes"], name)
        require(sha(path) == manifest[name]["sha256"], name)
        return np.load(path, allow_pickle=False)

    with (verified("benchmark/bank_dev.npz") as cohort,
          verified("workstation/fixed/prefix/admission_selected.npz") as late,
          verified("workstation/envelope/orders.npz") as early):
        n, m, t = spec["queries"], spec["later_rows"], spec["catalogue"]
        require(np.array_equal(cohort["q"], np.arange(n)), "Query order")
        for name in ("q", "groups", "fold"):
            require(np.array_equal(late[name], cohort[name][:m]), name)
        ok = cohort["ok"]
        require(ok.sum() == spec["eligible"] and np.array_equal(late["eligible"], ok), "Eligibility")
        pos, neg = cohort["pos"], cohort["neg"]
        require(not np.intersect1d(pos, neg).size, "Conflicting signs")
        counts = np.bincount(pos // t, minlength=n)
        use = counts > 0
        require(use.sum() == spec["positive"], "Unexpected positive denominator")
        for expected in spec["rows"]:
            left, right = expected["name"].split("+")
            out = np.vstack((late[left], early[right]))
            require(out.shape == (n, 10) and out.min() >= 0 and out.max() < t, "Rank bounds")
            require(ok[out].all() and (np.diff(np.sort(out, axis=1), axis=1) > 0).all(), "Invalid top ten")
            if expected["name"] == spec["production"]:
                require(np.array_equal(out, cohort["rank_original"]), "Incumbent order")
            keys = t * np.arange(n)[:, None] + out
            hit, weak = np.isin(keys, pos), np.isin(keys, neg)
            ap = (hit * hit.cumsum(1) / np.arange(1, 11)).sum(1)
            metrics = dict(
                map10=(ap[use] / counts[use]).mean(),
                hit1=hit[use, 0].mean(),
                recall10=(hit.sum(1)[use] / counts[use]).mean(),
                active=hit.sum(), weak=weak.sum(), weak1=weak[:, 0].sum(),
            )
            for field, score in metrics.items():
                require(abs(score - float(expected[field])) < 1e-10, (expected["name"], field))
            print(expected["name"], f"{metrics['map10']:.8f}", metrics["active"], metrics["weak"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, help="Directory with the approved grouped development bank")
    parser.add_argument("--workstation", type=Path, help="Staged early and later prediction trees")
    args = parser.parse_args()
    if bool(args.benchmark) != bool(args.workstation):
        parser.error("Pass both private roots or omit both")
    verify()
    if args.benchmark:
        replay(args.benchmark, args.workstation)
