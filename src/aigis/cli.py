"""JSON API/CLI with separate reference-ligand k and output-target K."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from .config import PRESETS

def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'fusion':
        from .fusion import FusionPredictor, resources
        from ._prediction_cli import run
        return run(argv[1:], 'fusion', resources, FusionPredictor)
    if argv and argv[0] == 'expanded':
        from .expanded import ExpandedPredictor, resources
        from ._prediction_cli import run
        return run(argv[1:], 'expanded', resources, ExpandedPredictor)
    if argv and argv[0] == 'general':
        from ._prediction_cli import run
        from .predictor import TargetPredictor
        return run(argv[1:], 'general', None, TargetPredictor)
    if argv and argv[0] == 'compact':
        from .compact.cli import main as compact_main
        return compact_main(argv[1:])
    if argv and argv[0] == 'transfer':
        from .transfer.cli import main as transfer_main
        return transfer_main(argv[1:])
    if argv and argv[0] == 'research':
        from .framework.cli import main as research_main
        return research_main(argv[1:])
    parser = argparse.ArgumentParser(prog="aigis", description="AIGIS chemical evidence engine")
    commands = parser.add_subparsers(dest="command", required=True)
    predict = commands.add_parser("predict")
    predict.add_argument("--reference", required=True)
    predict.add_argument("--smiles", required=True)
    predict.add_argument("--query-id")
    predict.add_argument("--configuration", default="aigis_default", help="Preset name or JSON config path")
    predict.add_argument("--top-k", type=int, default=10, help="Final protein budget K; retrieval k belongs to configuration")
    predict.add_argument("--evidence-out", help="Optional .npy compact evidence vector")
    predict.add_argument("--expected-index-sha256")
    info = commands.add_parser("index")
    info.add_argument("--reference", required=True)
    commands.add_parser("configurations")
    commands.add_parser("fusion", help="Rank targets from broad and measured evidence")
    commands.add_parser("expanded", help="Optional ChEMBL and patent rankings and kinase probe selection")
    commands.add_parser("general", help="Integrated human target prediction from compact and paired models")
    commands.add_parser("compact", help="Pretrained CPU inference and compact model resources")
    commands.add_parser("transfer", help="Research affinity and inhibition rankings with protein links")
    commands.add_parser("research", help="Opt-in evidence artifacts, graph construction, training and scoring")
    args = parser.parse_args(argv)
    try:
        if args.command == "configurations":
            from .config import load_configuration
            print(json.dumps({name: load_configuration(name).to_dict() for name in PRESETS}, indent=2))
            return 0
        if args.command == "index":
            from dataclasses import asdict
            from .data.reference import ReferenceData
            with ReferenceData(args.reference) as ref:
                print(json.dumps({"sha256": ref.protein_index.sha256, "global_order_sha256": ref.protein_index.global_order_sha256,
                    "global_size": ref.protein_index.global_size, "proteins": [asdict(r) for r in ref.protein_index.records]}, indent=2))
            return 0
        from .chemistry.predictor import ChemicalPredictor
        with ChemicalPredictor(args.reference, args.configuration, expected_index_sha256=args.expected_index_sha256) as predictor:
            result = predictor.analyze(args.smiles, args.query_id)
            if args.evidence_out:
                path = Path(args.evidence_out)
                path.parent.mkdir(parents=True, exist_ok=True)
                np.save(path, result.vector)
            print(json.dumps({"configuration": predictor.configuration.to_dict(), "protein_index_sha256": result.protein_index_sha256,
                "retrieved_ligands": len(result.retrieved_ligands), "candidate_proteins": len(result.predictions),
                "query_equivalent_reference_records_excluded": len(result.excluded_reference_positions),
                "predictions": [row.to_dict() for row in result.top(args.top_k)]}, indent=2))
        return 0
    except (ValueError, OSError, KeyError) as error:
        print("aigis: " + str(error), file=sys.stderr)
        return 2

if __name__ == "__main__":
    raise SystemExit(main())
