"""Compare fresh fingerprints and predictions to saved development arrays, without fitting."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from aigis.phase15.molecular import Molecular, MolecularEngine, direct_fit, dose
from aigis.phase15.molecular.assets import Assets, read


def compare_fits(a):
    for name in ("cb", "expanded", "fastdecision", "early", "earlier_fastdecision"):
        data = direct_fit.registry(a, name)
        historical = (
            a.outputs.parent.parent if name.endswith("fastdecision") else a.expansion
        )
        for seed in direct_fit.SEEDS:
            cfg = direct_fit.recipe(name, seed)
            cfg["completed"] = 15
            if name.endswith("fastdecision"):
                cfg["materialised"] = name == "fastdecision"
                if name == "earlier_fastdecision":
                    cfg["reference_sha256"] = data["refhash"]
            path = historical / "fits" / cfg["name"] / "final.npz"
            if json.loads(read(path, "_cfg")["_cfg"].tobytes()) != cfg:
                raise AssertionError("Different fit settings for " + cfg["name"])
        if name.endswith("fastdecision"):
            coords, _, pairs = direct_fit.contrast_inputs(a, data)
            sample = list(direct_fit.sample_contrasts(coords, pairs, 3401, 1, "cpu"))
            if sum(len(b[0]) for b in sample) != 65536:
                raise AssertionError("Incorrect comparison count")
        print(name, len(data["y"]), "records, three saved configurations matched")


def verify(root, device, n, dense, dose_check):
    if not 1 <= n <= 256:
        raise ValueError("Select 1 to 256 development queries")
    a = Assets(root)
    compare_fits(a)
    with (a.outputs / "sets/23.tsv").open(encoding="utf8") as stream:
        smiles = [
            row["sm"]
            for _, row in zip(range(n), csv.DictReader(stream, delimiter="\t"))
        ]
    engine = MolecularEngine(root, device)
    features = engine.encode(smiles)
    np.testing.assert_array_equal(
        features.packed, read(a.outputs / "local/23.npz", "five")["five"][:n]
    )
    ids = read(a.mol / "mapping.npz", "q")["q"][:n]
    for field, z in (("graph", features.graph), ("language", features.text)):
        expected = np.empty_like(z)
        for base in np.unique(ids // 2048) * 2048:
            k = (ids // 2048) == base // 2048
            ref = read(a.vectors / f"{base:06d}.npz", field)
            expected[k] = ref[field][ids[k] - base]
        np.testing.assert_allclose(z, expected, atol=1.0e-5, rtol=1.0e-5)
        print(field, "maximum error", float(np.abs(z - expected).max()))
    broad, general = a.parents("23")
    pred = engine.predict(features, broad[:n], general[:n])
    cache = Molecular(root)
    np.testing.assert_array_equal(pred.top, cache.top[:n])
    np.testing.assert_array_equal(pred.novel, cache.novel[:n])
    coord = read(a.fusion / "combined_anchor.npz", "q", "t")
    keep = coord["q"] < n
    q, t = coord["q"][keep], coord["t"][keep].astype("i8")
    for method in ("score", "spread"):
        value, archive = (getattr(z, method)(q, t) for z in [pred, cache])
        np.testing.assert_allclose(value, archive, atol=2.0e-5, rtol=1.0e-5)
        print(method, "maximum error", float(np.nanmax(np.abs(value - archive))))
    for name, value, archive in zip(
        ("joint", "coupled", "hard"), pred.joint(q, t), cache.joint(q, t), strict=True
    ):
        if value.keys() != archive.keys():
            raise AssertionError("Different fields")
        errors = {k: float(np.max(np.abs(v - archive[k]))) for k, v in value.items()}
        for k, v in value.items():
            # The archived network forward used TF32 across a different batch width.
            np.testing.assert_allclose(v, archive[k], atol=0.02, rtol=1.0e-4)
        print(name, "maximum error", max(errors.values()))
    if dense:
        for value, archive in zip(
            pred.evidence(q, t), cache.evidence(q, t), strict=True
        ):
            if value.dtype.kind == "f":
                np.testing.assert_allclose(value, archive, atol=4.0e-5, rtol=1.0e-5)
            else:
                np.testing.assert_array_equal(value, archive)
            print(
                "evidence",
                value.shape,
                "maximum error",
                float(np.abs(value - archive).max()),
            )
    if dose_check:
        data = read(
            a.fusion / "support/council/bounded/dose.npz",
            "pure_oof_order",
            "pure_oof_score",
        )
        ids, score = (v[:n] for v in data.values())
        for variant in ("raw", "mixed"):
            field = "pure_oof__" + variant
            expected = read(
                a.mol / "selectivity/dose23/updated/permutation.npz", field
            )[field][:n]
            result = dose.order(root, features.packed, ids, score, variant=variant)
            np.testing.assert_array_equal(
                result, np.take_along_axis(ids, expected, axis=1)
            )
            print(variant, "exact dose ordering", n)
    print("Passed", n, "molecules and", len(q), "candidate rows")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--n", type=int, default=16)
    p.add_argument("--dense", action="store_true")
    p.add_argument("--dose", action="store_true")
    args = p.parse_args()
    verify(args.root, args.device, args.n, args.dense, args.dose)
