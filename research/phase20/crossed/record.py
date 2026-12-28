"""Verify selected signed reports before extracting aggregate development results.

Usage: python record.py $XX/crossed output_folder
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
           "examples_a", "preferences_a")
MEASURES = ("auroc", "ap", "within_drug", "within_protein")
COLUMNS = ("n", "positive", *MEASURES, "pairs_drug", "pairs_protein")
BASELINES = ("reference", "midpoint")
SELECT = {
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


def take(root, dest):
    assets = {}
    table = []
    effects = []
    for study in STUDIES:
        for tag, expected in [("bindingdb", 14928), ("biosnap", 9766)]:
            path = root / study / "report" / tag
            stamp = path / "verified.json"
            cert = json.loads(stamp.read_bytes())
            if cert["tag"] != tag:
                raise ValueError("Incorrect panel")
            for name in ("summary.tsv", "comparisons.tsv", "support.tsv", "seeds.tsv"):
                if digest(path / name) != cert["files"][name]:
                    raise ValueError(f"Table changed in {study} on {tag}")
            for name, code in cert["code"].items():
                if Path(name).name != name or digest(HERE / name) != code:
                    raise ValueError("Changed metric source")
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
    write(dest / "paired.tsv", effects)
    (dest / "receipts.json").write_text(json.dumps(assets, sort_keys=True, indent=2) + "\n",
                                        encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    take(args.root, args.dest)
