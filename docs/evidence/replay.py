"""Re-score only the archived, digest-locked development predictions.

Requires Python 3.11, NumPy and SciPy. The private inputs are absent from
the public repository. No model is loaded. See benchmark-comparison.md.
"""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
from scipy.stats import t


COHORT = "836f047c7e3cf0d5dbbe71568733d9bc41b43995e60e1b57c8c04c7ebf92ae3f"
NATIVE = "866bf27cc494c0fa39b2413cd024e954bd5e0709d026fcb15e47bd86d9ae3e36"
LEADERS = "e704c8bcc8aad1b8fc53f832f4f00af84ab52e11234d683f75582a8a42e2fff3"
ROLES = [
    "97161506c7cd6c1b3557b3adeee9e465f2d7d6733ea2c84cbabc848554515962",
    "78b83af4c98b7dc1063696127445504956cc76e869cef145bc220450c34476d5",
    "4c3a8d06cf9ef3775150125e3b9683c6a51c68049f92282979d04f1ffe326e28",
    "f87a889557bce3173b5f190b80b4ded48254cb535ca7a16b87e9db62419fc023",
]
WIDTH = 2637  # Stored target addresses, including ineligible positions.


def check(valid, message):
    if not valid:
        raise ValueError(message)


def packet(path, expected, fields):
    with path.open("rb") as stream:
        check(hashlib.file_digest(stream, "sha256").hexdigest() == expected,
              f"Wrong development packet: {path.name}")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as array:
            return {field: array[field] for field in fields}


def load(args):
    native = packet(args.native, NATIVE, [
        "q", "groups", "fold", "kernel", "kernel_joint", "agreement", "agreement_joint"
    ])
    rows = native["q"].astype(np.int64)
    check(np.array_equal(rows, np.delete(np.arange(18324), 15874)), "Wrong roster")
    names = ["independent", "joint", "community"]
    parts = []
    for role, digest in enumerate(ROLES):
        part = packet(args.roles / f"windows-{role}.npz", digest, ["q", *names])
        expected = rows[native["fold"] == role]
        check(np.array_equal(np.sort(part["q"]), expected), "Different omitted role")
        parts.append(part)
    index = np.argsort(np.concatenate([p["q"] for p in parts]))
    orders = {k: native[k] for k in ("kernel", "kernel_joint", "agreement", "agreement_joint")}
    for name in names:
        orders["learned_" + name] = np.concatenate([p[name] for p in parts])[index]
    leaders = packet(args.leaders, LEADERS, [
        "ind_xx", "joint_xx", "ind_primary_maximum", "joint_high_rescue_maximum"
    ])
    orders.update({key: values[rows] for key, values in leaders.items()})
    cohort = packet(args.cohort, COHORT, ["groups", "fold", "ok", "sim", "pos", "neg"])
    for key in ("groups", "fold"):
        check(np.array_equal(cohort[key][rows], native[key]), "Grouping mismatch")
    check(cohort["ok"].sum() == 2117, "Eligibility mismatch")
    return rows, cohort, orders


def effect(values, groups):
    """Paired query mean and a t interval with chemical groups as clusters."""
    _, index, sizes = np.unique(groups, return_inverse=True, return_counts=True)
    totals = np.bincount(index, weights=values)
    m = len(sizes)
    mean = values.mean()
    wins, losses = (values > 1e-12).sum(), (values < -1e-12).sum()
    se = np.sqrt(m / (m - 1)) * np.linalg.norm(totals - sizes * mean) / len(values)
    margin = t.ppf(0.975, m - 1) * se
    deleted = (values.sum() - totals) / (len(values) - sizes)
    return dict(groups=m, delta_map10=mean, low95=mean - margin, high95=mean + margin,
                omit_one_min=deleted.min(), omit_one_max=deleted.max(),
                wins=wins, ties=len(values) - wins - losses, losses=losses)


def score(rows, bank, orders):
    actives = np.bincount(bank["pos"] // WIDTH, minlength=21856)[rows]
    weak = np.bincount(bank["neg"] // WIDTH, minlength=21856)[rows]
    groups, sim = bank["groups"][rows], bank["sim"][rows]
    masks = {
        "all": np.ones(len(rows), dtype=bool),
        "sim_lt_035": sim < 0.35,
        "sim_lt_040": sim < 0.40,
        "sim_040_lt_060": (sim >= 0.40) & (sim < 0.60),
        "sim_ge_060": sim >= 0.60,
        "multiple_actives": actives > 1,
        "both_signs": (actives > 0) & (weak > 0),
        "weak_only": (actives == 0) & (weak > 0),
    }
    for role in range(4):
        masks[f"role_{role}"] = bank["fold"][rows] == role
    metrics, contrasts, aps, matched = [], [], {}, {}
    for name, order in orders.items():
        check(order.shape == (len(rows), 10) and order.min() >= 0 and
              order.max() < WIDTH and bank["ok"][order].all() and
              np.all(np.diff(np.sort(order, axis=1), axis=1) > 0), "Invalid slate")
        keys = rows[:, None] * WIDTH + order
        hit = np.isin(keys, bank["pos"], kind="sort")
        miss = np.isin(keys, bank["neg"], kind="sort")
        check(not (hit & miss).any(), "Conflicting measured signs")
        matched[name] = {"active": keys[hit], "weak": keys[miss]}
        precision = hit.cumsum(axis=1) / np.arange(1, 11)
        aps[name] = (hit * precision).sum(axis=1) / np.maximum(actives, 1)
        for panel, mask in masks.items():
            pos = mask & (actives > 0)
            metrics.append(dict(
                panel=panel, ordering=name, n=mask.sum(), positive=pos.sum(),
                active_labels=actives[mask].sum(), weak_labels=weak[mask].sum(),
                map10=aps[name][pos].mean() if pos.any() else "",
                hit1=hit[pos, 0].mean() if pos.any() else "",
                recall10=(hit[pos].sum(axis=1) / actives[pos]).mean() if pos.any() else "",
                active1=hit[mask, 0].sum(), weak1=miss[mask, 0].sum(),
                active3=hit[mask, :3].sum(), weak3=miss[mask, :3].sum(),
                active10=hit[mask].sum(), weak10=miss[mask].sum(),
            ))
    comparisons = [
        ("learned_independent", "agreement"),
        ("learned_joint", "agreement_joint"),
        ("learned_community", "agreement_joint"),
        ("learned_independent", "ind_primary_maximum"),
        ("learned_joint", "joint_high_rescue_maximum"),
        ("learned_community", "joint_high_rescue_maximum"),
        ("learned_community", "learned_joint"),
        ("learned_community", "learned_independent"),
    ]
    for left, right in comparisons:
        overlap = {}
        for sign in ("active", "weak"):
            a, b = matched[left][sign], matched[right][sign]
            shared = len(np.intersect1d(a, b))
            overlap[f"{sign}_left_only"] = len(a) - shared
            overlap[f"{sign}_right_only"] = len(b) - shared
            overlap[f"{sign}_both"] = shared
        for panel, mask in masks.items():
            pos = mask & (actives > 0)
            if pos.any():
                delta = (aps[left] - aps[right])[pos]
                contrasts.append(dict(panel=panel, left=left, right=right, positive=pos.sum(),
                                      **effect(delta, groups[pos]),
                                      **(overlap if panel == "all" else {})))
    return {"matched.csv": metrics, "contrasts.csv": contrasts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("native", "leaders", "roles", "cohort", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    outputs = score(*load(args))
    args.output.mkdir(exist_ok=False, parents=True)
    for filename, rows in outputs.items():
        with (args.output / filename).open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            for row in rows:
                writer.writerow({k: f"{v:.10f}" if isinstance(v, (float, np.floating)) else v
                                 for k, v in row.items()})


if __name__ == "__main__":
    main()
