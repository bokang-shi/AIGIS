"""Read-only Phase XV development check. No labels or independent outcomes are read."""

import argparse
from pathlib import Path

import numpy as np

from aigis.phase15 import biology
from aigis.phase15.biology._resources import competition, fitted, read


def check_cached(root):
    """Recalculate all four offset columns using the saved donor prefixes."""
    engine = biology.GatedTransfer(root)
    dev = biology.load_offsets(root, "dev")
    folder = fitted(root)
    layout = read(folder.parent / "fusion" / "combined_anchor.npz", "q", "t")
    start = first = 0
    for tag in ("23", "dev"):
        warm = read(folder / f"warm_{tag}.npz", "q", "t", "x", "names")
        donors = read(
            folder / f"donors_{tag}.npz", "t", "count", "active", "weak", "X", "Y"
        )
        q, t = warm["q"], warm["t"]
        records = slice(first, first + len(q))
        np.testing.assert_array_equal(layout["q"][records], q + start)
        np.testing.assert_array_equal(layout["t"][records], t)
        direct = warm["x"][:, warm["names"].tolist().index("hi")]
        values = engine.project_cached(q, t, direct, donors)
        np.testing.assert_allclose(values, dev[records], atol=3e-6, rtol=3e-6)
        diff = np.abs(values - dev[records]).max(0)
        print(
            f"{tag} archive checked, {len(q)} candidate rows, max error by field {diff}"
        )
        first += len(q)
        start += len(donors["active"])
    if first != len(dev) or first != len(layout["t"]):
        raise ValueError("Offset archive has uncovered candidate rows.")


def development_input(root, era, n):
    """Reassemble the original development query inputs from fingerprint and rank files."""
    out = competition(root)
    folder = Path(root) / "phase14_2026-12-19" / "fusion"
    if era == "all":
        m = {}
        for key, filename in (("wide_rank", "broad23"), ("aigis_expand", "general23")):
            m[key] = read(folder / f"{filename}.npz", key + "__both")[key + "__both"][
                :n, :30
            ]
        m["distW"] = read(out / "breadth/hits/23/000000.npz", "nearest")["nearest"][:n]
        for key in ("C", "P23", "B"):
            with np.load(out.parents[1] / f"analogues/hits/{key}/23.npz") as hits:
                if "tanimoto" in hits:
                    m["dist" + key] = hits["tanimoto"][:n]
                else:
                    sim = hits["sim"][:n, 0]
                    m["dist" + key] = sim / (2.0 - sim)
        return m, read(out / "local/23.npz", "five")["five"][:n], 0, "23"
    data = read(
        folder / "general34.npz",
        "ids",
        "wide_rank",
        "aigis_expand",
        "distW",
        "distC",
        "distB",
        "distP23",
    )
    indices = read(out / "breadth/parts.npz", "dev")["dev"][data.pop("ids")[:n]]
    five = np.empty((n, 5, 256), "u1")
    for block in np.unique(indices // 8192):
        selected = indices // 8192 == block
        fp = read(out / f"breadth/blocks/{block * 8192:07d}.npz", "x")["x"]
        five[selected] = fp[indices[selected] % 8192]
    return {k: v[:n] for k, v in data.items()}, five, 18324, "dev"


def check_fresh(root, era, n, native):
    """Rescan held development molecules without accessing their annotations."""
    folder = fitted(root)
    fusion = folder.parent / "fusion"
    m, five, start, tag = development_input(root, era, n)
    row = slice(start, start + n)
    engine = biology.GatedTransfer(root)
    wide = engine.scan(five, era, native=native)
    raw = biology.sparse_scan(root, five, era, wide=wide, native=native)
    for key in ("W", "B", "C", "P23", "-W", "-C", "-P23"):
        old = read(fusion / f"specialty/{tag}{key}.npz", "t", "z", "count")
        np.testing.assert_array_equal(raw["t"], old["t"])
        np.testing.assert_array_equal(raw[key + "_support"], old["count"])
        np.testing.assert_allclose(raw[key], old["z"][:n], rtol=1e-6, atol=1e-7)
        del old

    def subset(q):
        return (q >= start) & (q < start + n)

    graph = biology.GraphNominator(root, era)
    old = read(folder / "nomination.npz", "q", "t", "x", "new", "names")
    keep = subset(old["q"])
    result = graph.predict(m, (old["q"][keep] - start, old["t"][keep]))
    np.testing.assert_array_equal(result["ids"].ravel(), old["t"][keep & old["new"]])
    np.testing.assert_array_equal(result["names"], old["names"])
    np.testing.assert_allclose(result["features"], old["x"][keep], rtol=3e-6, atol=3e-6)
    del old

    pool = read(fusion / "pool.npz", "q", "t", "head", "feat", "names")
    selected = subset(pool["q"])
    before = selected & (pool["head"] < 5)
    ids, features = biology.compressed(
        raw, pool["q"][before] - start, pool["t"][before]
    )
    extra = selected & (pool["head"] == 5)
    np.testing.assert_array_equal(pool["t"][extra], ids.ravel())
    np.testing.assert_array_equal(pool["names"], list(features))
    order = np.r_[np.flatnonzero(before), np.flatnonzero(extra)]
    np.testing.assert_allclose(
        pool["feat"][order],
        np.column_stack(list(features.values())),
        atol=3e-6,
        rtol=3e-6,
    )
    sparse = biology.SparseNominator(graph, raw["t"])
    result = sparse.predict(
        raw, slice(None), pool["q"][selected] - start, pool["t"][selected]
    )
    old = read(folder / "sparse20.npz", "ids", "names", "x")
    np.testing.assert_array_equal(result["ids"], old["ids"][row])
    np.testing.assert_array_equal(result["names"], old["names"])
    np.testing.assert_allclose(result["x"], old["x"][row], atol=3e-6, rtol=3e-6)
    del pool, old, graph

    layout = read(fusion / "combined_anchor.npz", "q", "t")
    selected = subset(layout["q"])
    q, t = layout["q"][selected] - start, layout["t"][selected]
    calibration = biology.SparseCalibration(root, era)
    channels = calibration.predict(raw, five, q, t)
    old = read(folder / "hybrid_cal.npz", "q", "ix", "names", "x")
    keep = subset(old["q"])
    ref = np.zeros((len(q), len(channels)), "f")
    ref[old["ix"][keep] - np.flatnonzero(selected)[0]] = old["x"][keep]
    np.testing.assert_array_equal(old["names"], list(channels))
    np.testing.assert_allclose(
        ref, np.column_stack(list(channels.values())), atol=3e-6, rtol=3e-6
    )
    projected = engine.project(q, t, *wide)
    dev = biology.load_offsets(root, "dev")[selected]
    np.testing.assert_allclose(projected, dev, rtol=3e-6, atol=3e-6)
    print(
        f"{era} fresh scan checked, {n} queries, {len(q)} candidates, max offset error {np.max(np.abs(projected - dev))}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--native", type=Path, help="Trusted compiled scan library.")
    parser.add_argument(
        "--fresh",
        type=int,
        default=0,
        help="Also check this many new scans per reference horizon.",
    )
    args = parser.parse_args()
    if not 0 <= args.fresh <= 256:
        parser.error("Use a batch between 0 and 256 queries.")
    check_cached(args.root)
    if args.fresh:
        native = biology.NativeScan(args.native) if args.native else None
        for key in ("all", "early"):
            check_fresh(args.root, key, args.fresh, native)
