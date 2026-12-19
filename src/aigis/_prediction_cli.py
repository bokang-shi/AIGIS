"""Local command line for general and endpoint-specific human-target rankers."""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import sys
from pathlib import Path


def _read_molecules(path: Path) -> tuple[list[str], list[str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        if path.suffix.lower() == ".csv":
            rows = csv.DictReader(f)
            if "smiles" not in (rows.fieldnames or []):
                raise ValueError(
                    "A CSV needs a smiles column and may include an id column."
                )
            values = [
                (r.get("id") or str(j), r.get("smiles")) for j, r in enumerate(rows, 1)
            ]
        else:
            values = [(str(i), s.strip()) for i, s in enumerate(f, 1) if s.strip()]
    if not values:
        raise ValueError("No molecules in the input file.")
    return [r[0] for r in values], [r[1] for r in values]


def flatten(item: dict) -> dict:
    """Convert one ranked target to the same flat record for API and browser exports."""
    d = {k: v for k, v in item.items() if k not in {"evidence", "strongest_link"}}
    for endpoint, lanes in item.get("evidence", {}).items():
        for response, data in lanes.items():
            for k, value in data.items():
                d[f"{endpoint}_{response}_{k}"] = value
    for k, value in (item.get("strongest_link") or {}).items():
        d["link_" + k] = value
    return d


def csv_text(rows: list[dict], transfer: bool) -> str:
    f = io.StringIO(newline="")
    names = [
        "id",
        "bundle",
        "rank",
        "symbol",
        "accession",
        "score",
        "affinity_evidence",
        "alternative_study_evidence",
        "neural_addition",
        "closest_joint_similarity",
        "same_morgan2_as_reference",
        "disconnected_input",
    ]
    if transfer:
        names = (
            names[:6]
            + [
                "chembl_target_id",
                "endpoint",
                "selection_utility",
                "rank_without_messages",
                "has_ligand_records",
                "weak_penalty",
                "integration",
                "score_type",
                "link_accession",
                "link_symbol",
                "link_relation",
                "link_similarity",
            ]
            + names[-3:]
        )
        names.extend(
            f"{endpoint}_{response}_{field}"
            for endpoint in ("affinity", "inhibition")
            for response in ("positive", "weak")
            for field in ("ligands", "closest_id", "similarity")
        )
    else:
        names.extend(
            [
                "affinity_positive_count",
                "affinity_weak_count",
                "affinity_positive_similarity",
                "affinity_weak_similarity",
            ]
        )
    if rows and rows[0].get("integration") == "integrated":
        names.extend(
            [
                "candidate_count",
                "candidate_universe_size",
                "compact_candidate_count",
                "reference_view",
                "paired_reference_view",
                "integration",
                "score_type",
                "chembl_target_id",
                "compact_eligible",
                "compact_rank",
                "compact_contribution",
                "paired_contribution",
                "leading_endpoint",
                "rank_without_messages",
                "has_ligand_records",
                "paired_ligand_records",
                "link_accession",
                "link_symbol",
                "link_relation",
                "link_similarity",
            ]
        )
        names.extend(
            f"{endpoint}_{response}_{field}"
            for endpoint in ("affinity", "inhibition")
            for response in ("positive", "weak")
            for field in ("ligands", "closest_id", "similarity")
        )
    if rows and rows[0].get("integration") == "fusion":
        names = [
            "id", "bundle", "task", "parent_smiles", "rank", "symbol", "accession",
            "chembl_target_id", "score", "stage", "broad_rank", "general_rank",
            "closest_active", "broad_weight", "broad_records", "assay_active", "assay_weak",
            "candidate_count", "candidate_universe_size", "integration",
            "score_type", "reference_view", "disconnected_input",
        ]
    if rows and rows[0].get("integration") == "expanded":
        names = [
            "id", "bundle", "task", "parent_smiles", "rank", "symbol", "accession",
            "chembl_target_id", "score", "affinity_mass", "inhibition_mass", "broad_mass",
            "broad_records", "candidate_count", "candidate_universe_size", "integration",
            "score_type", "reference_view", "disconnected_input", "excluded_accessions",
        ]
        names.extend(f"{source}_{endpoint}_{kind}" for source in ("chembl", "patent")
                     for endpoint in ("affinity", "inhibition") for kind in ("active", "weak"))
    writer = csv.DictWriter(f, fieldnames=names, lineterminator="\n")
    writer.writeheader()
    for result in rows:
        common = {n: result[n] for n in names if n in result}
        if "excluded_accessions" in common:
            common["excluded_accessions"] = " ".join(common["excluded_accessions"])
        if common["id"].lstrip().startswith(("=", "+", "-", "@")):
            common["id"] = "'" + common["id"]
        for item in result["targets"]:
            writer.writerow({**common, **flatten(item)})
    return f.getvalue()


def _json(value) -> str:
    return json.dumps(value, indent=2, allow_nan=False) + "\n"


def run(argv, kind, resources, predictor_type):
    expanded = kind == "expanded"
    transfer = kind == "transfer"
    general = kind == "general"
    parser = argparse.ArgumentParser(
        prog=f"aigis {kind}",
        description="Offline human-target predictions using verified local models.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    if not general:
        commands.add_parser(
            "list", help="List supported data bundles without downloading anything"
        )
        install = commands.add_parser(
            "install", help="Install a local data-only model ZIP in a new directory"
        )
        install.add_argument("archive", type=Path)
        check = commands.add_parser("verify", help="Verify all model checksums")
    query = commands.add_parser(
        "predict", help="Rank targets for one or more parent structures"
    )
    if general:
        for key in ("compact", "transfer"):
            env = f"AIGIS_{key.upper()}_DIR"
            query.add_argument(
                f"--{key}-dir",
                type=Path,
                default=os.environ.get(env),
                help=f"Installed {key} bundle, defaults to {env}",
            )
    else:
        for cmd in (install, check, query):
            cmd.add_argument(
                "--model-dir",
                type=Path,
                help=f"Model directory, defaults to AIGIS_{kind.upper()}_DIR",
            )
    source = query.add_mutually_exclusive_group(required=True)
    source.add_argument("--smiles", nargs="+", help="One or more quoted SMILES strings")
    source.add_argument(
        "--input",
        type=Path,
        help="CSV with smiles and optional id, or one SMILES per line",
    )
    query.add_argument(
        "--top-k", type=int, default=10, help="Maximum proteins per query (default 10)"
    )
    query.add_argument("--format", choices=["json", "csv"], default="json")
    query.add_argument(
        "--output", type=Path, help="Write to a new file instead of stdout"
    )
    if transfer:
        query.add_argument(
            "--endpoint",
            required=True,
            choices=("affinity", "inhibition"),
            help="Rank by Ki/Kd affinity or IC50 inhibition evidence",
        )
    if expanded:
        query.add_argument("--task", choices=("general", "affinity", "inhibition"), default="general")
        query.add_argument("--exclude", nargs="+", default=[], metavar="TARGET",
                           help="Omit these known targets from each result")
        probes = commands.add_parser("probes", help="Choose two contrasting kinase assays")
        probes.add_argument("--model-dir", type=Path, help="Expanded model folder or AIGIS_EXPANDED_DIR")
        probes.add_argument("--pair", nargs=2, required=True, metavar=("FIRST", "SECOND"))
        probes.add_argument("--panel", nargs="+", help="Eligible assay targets, defaults to all covered kinases")
    args = parser.parse_args(argv)
    try:
        if args.command == "list":
            text = _json(
                [
                    {
                        "bundle": name,
                        "reference_view": s["view"],
                        "unpacked_bytes": s["unpacked_bytes"],
                    }
                    for name, s in resources.registry().items()
                ]
            )
        elif args.command == "verify":
            text = _json(resources.verify_model(args.model_dir))
        elif args.command == "probes":
            model = predictor_type(args.model_dir)
            text = _json(model.probes(*args.pair, panel=args.panel))
        elif args.command == "install":
            text = _json(resources.install_model(args.archive, args.model_dir))
        else:
            if args.top_k < 1:
                raise ValueError("--top-k must be positive.")
            if args.output and args.output.exists():
                raise FileExistsError(f"Output already exists: {args.output}")
            if args.input:
                ids, strings = _read_molecules(args.input)
            else:
                strings = args.smiles
                ids = [str(i + 1) for i in range(len(strings))]
            if general:
                predictor = predictor_type(
                    compact_dir=args.compact_dir,
                    transfer_dir=args.transfer_dir,
                    general_mode="integrated",
                )
            else:
                predictor = predictor_type(args.model_dir)
            options = {"endpoint": args.endpoint} if transfer else {}
            if expanded:
                options = {"task": args.task, "exclude": args.exclude}
            results = predictor.predict_many(strings, top_k=args.top_k, **options)
            rows = [dict(id=i, **r) for i, r in zip(ids, results)]
            text = csv_text(rows, transfer) if args.format == "csv" else _json(rows)
            if args.output:
                with args.output.open("x", encoding="utf-8", newline="") as f:
                    f.write(text)
                return 0
        sys.stdout.write(text)
        return 0
    except (ValueError, OSError, ImportError) as exc:
        print(f"aigis {kind}: {exc}", file=sys.stderr)
        return 2
