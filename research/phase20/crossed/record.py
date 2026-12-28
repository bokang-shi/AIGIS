"""Verify selected signed reports before extracting aggregate development results.

Usage: python record.py "$XX/crossed" output_folder --upstream "$ANNOTATION_SOURCE"
Only whitelisted aggregate fields leave the private runtime.
"""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDIES = ("series_a", "trails_a", "coexposure_a", "trails_b", "compromise_a",
           "examples_a", "preferences_a", "location_a", "regime_a",
           "regime_location_a", "integration_a", "panel_controls_a",
           "shape_a", "profile_a", "repeat_profiles_a",
           "annotation_profiles_a", "conditioned_a")
BINDING_ONLY = {"regime_location_a", "integration_a", "panel_controls_a",
                "shape_a", "profile_a", "repeat_profiles_a",
                "annotation_profiles_a", "conditioned_a"}
MEASURES = ("auroc", "ap", "within_drug", "within_protein")
COLUMNS = ("n", "positive", *MEASURES, "pairs_drug", "pairs_protein")
BASELINES = ("reference", "midpoint")
EXTENSIONS = {"annotation_profiles_a", "conditioned_a"}
SELECT = {
    "annotation_profiles_a": ("wide", "replicated", "with_mask", "with_structure", "rotate", "strict",
                              "mean_control", "real_minus_random", "real_minus_strict", "real_minus_rotated",
                              "original_control", "averaged", "extension", "combination"),
    "conditioned_a": ("no_t5", "replicated", "strict", "in_classifier", "in_fp", "in_reassigned",
                      "in_local", "in_language", "in_graph", "in_conformer", "in_joint", "in_decoy",
                      "in_pooled", "in_series", "change", "condition", "orientation", "mixed"),
    "shape_a": ("raw_shape", "raw_flat", "add_masked", "add_permuted", "bank_integrated",
                "add_moved", "add_flat", "add_decoy", "add_displacement", "add_fusion", "add_relocated"),
    "profile_a": ("uncovered_protein", "uncovered_pair", "intact_protein", "masked_protein", "wide",
                  "ordered_pair", "ordered_residual", "bank_integrated", "shuffled_protein", "only_difference"),
    "repeat_profiles_a": ("no_t5", "concordant", "extension", "ordered", "exposed", "sequence_only",
                          "conditional_alternate", "thinned", "double_reduction", "traditional",
                          "with_mask", "with_structure", "wide", "bank_integrated", "moved",
                          "uncovered_protein"),
    "panel_controls_a": ("three_shuffled", "six_real", "six_exchanged", "six_drugs", "six_additive",
                         "six_attenuated", "difference_receptor", "difference_beyond_chem",
                         "difference_interaction", "difference_stratum", "selective", "selective_add"),
    "location_a": ("uncentred", "full_mixed", "exchange_centre", "reinstate", "strong"),
    "regime_a": ("binary", "repeat_composition", "relabel", "receptor_swap", "reweighted"),
    "regime_location_a": ("partial_mix", "null_drug", "real_partial", "new_pair", "marginal_gain"),
    "integration_a": ("bank_aligned", "bank_counterfactual", "bank_permuted", "bank_chemical",
                      "bank_additive", "wide", "conditional_mixture", "bank_weak_prior",
                      "marginal_gain", "partial_mix"),
    "compromise_a": ("aligned_independent", "aligned_both_conditional", "shuffled_independent"),
    "examples_a": ("aligned_increment", "joint", "shuffled", "shuffled_plus", "molecule_plus"),
    "preferences_a": ("sequence", "aligned", "reassigned", "joint_contrasts"),
}
TOKEN = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")


def digest(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def tsv(p):
    with p.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def write(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        out = csv.DictWriter(stream, list(rows[0]), delimiter="\t", lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def take(root, dest, upstream=HERE):
    private = json.loads((HERE / "annotation_inputs.json").read_bytes())["dependencies"]
    assets = {}
    table = []
    effects = []
    for study in STUDIES:
        for tag, expected in [("bindingdb", 14928), ("biosnap", 9766)]:
            if study in BINDING_ONLY and tag != "bindingdb":
                continue
            path = root / study / "report" / tag
            stamp = path / "verified.json"
            cert = json.loads(stamp.read_bytes())
            if cert["tag"] != tag:
                raise ValueError("Incorrect panel")
            for name in ("summary.tsv", "comparisons.tsv", "support.tsv", "seeds.tsv"):
                if digest(path / name) != cert["files"][name]:
                    raise ValueError(f"Table changed in {study} on {tag}")
            source = dict(cert["code"])
            if study in BINDING_ONLY or study in ("location_a", "regime_a"):
                protocol = cert["protocol"]
                module = protocol.get("source", protocol)
                if not module or not any(k.endswith(".md") for k in module):
                    raise ValueError("Missing protocol manifest")
                for name, code in module.items():
                    if name in source and source[name] != code:
                        raise ValueError("Conflicting source versions")
                    source[name] = code
            for name, code in source.items():
                where = upstream if name in private else HERE
                if name in private and private[name] != code:
                    raise ValueError("Control dependency differs from the registered source")
                if Path(name).name != name or digest(where / name) != code:
                    raise ValueError(f"Changed study source {name}")
            key = f"{study}/report/{tag}"
            assets[key] = {
                "receipt": digest(stamp),
                "forecasts": cert["files"]["forecasts.npz"],
                "parent": cert["archive"],
                "summary": cert["files"]["summary.tsv"],
                "paired": cert["files"]["comparisons.tsv"],
                "records": len(cert["models"]),
            }
            choices = [cert["primary"], *SELECT.get(study, ())]
            rows = tsv(path / "summary.tsv")
            keep = set(choices) | set(BASELINES)
            if study == "compromise_a":
                keep.add("initial")
            seen = set()
            for row in rows:
                method = row["method"]
                if method not in keep:
                    continue
                if int(row["n"]) != expected or method in seen or not TOKEN.fullmatch(method):
                    raise ValueError("Unexpected method, count or identifier")
                seen.add(method)
                values = {m: row[m] for m in COLUMNS}
                if not all(0 <= float(values[m]) <= 1 for m in COLUMNS[2:]):
                    raise ValueError("Out-of-range measurement")
                int(values["positive"])
                kind = ("primary" if method == cert["primary"] else
                        "reference" if method in (*BASELINES, "initial") else "exploratory")
                table.append(dict(study=study, cohort=tag, method=method, role=kind, **values))
            if seen != keep:
                raise ValueError(f"Missing rows {keep - seen} in {key}")
            for r in tsv(path / "comparisons.tsv"):
                if r["method"] not in choices or r["method"] == r["reference"]:
                    continue
                if r["reference"] not in keep and r["reference"] not in (
                        "aligned_independent", "aligned_both_conditional"):
                    continue
                for m in MEASURES:
                    v, a, b = [float(r[m+t]) for t in ("", "_lo", "_hi")]
                    if not a-1e-9 <= v <= b+1e-9:
                        raise ValueError("Invalid interval")
                    effects.append(dict(study=study, cohort=tag, method=r["method"],
                                        reference=r["reference"], metric=m, delta=v, low=a,
                                        high=b, positive_allocations=int(r[m+"_positive"])))
    dest.mkdir(parents=True, exist_ok=False)
    write(dest / "estimates.tsv", table)
    write(dest / "paired.tsv", [r for r in effects if r["study"] not in EXTENSIONS])
    write(dest / "paired_extensions.tsv", [r for r in effects if r["study"] in EXTENSIONS])
    (dest / "receipts.json").write_text(json.dumps(assets, sort_keys=True, indent=2) + "\n",
                                        encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--upstream", type=Path, default=HERE, help="Private annotation source directory")
    args = parser.parse_args()
    take(args.root, args.dest, args.upstream)
