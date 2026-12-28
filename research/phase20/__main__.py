"""Run one non-public research job. See README.md for the two private installations."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import sys

from .backends import encode_established, run_established, run_reviewed
from .interface import Request, checked_json, digest, download, encode, ranked, write_new
from . import priority
from .runtime import installation
from . import extensions


def response_model(config: Path | None, chemistry_python: str | None):
    if config is None:
        raise ValueError("A separate response model installation is required.")
    paths = checked_json(config.read_bytes())
    if set(paths) != {"original_weights", "graded_weights", "axis"} or not all(
        type(p) is str and Path(p).is_absolute() for p in paths.values()
    ):
        raise ValueError("Expected three absolute paths in the private response configuration.")
    from .response import MixedResponseScorer
    return MixedResponseScorer(**paths, chemistry_python=chemistry_python)


def deliver(directory: Path, result: dict) -> dict:
    """Write the completion record last so consumers never use a partial result."""
    outputs = {"predictions.json": encode(result), "targets.tsv": download(result)}
    record = {"request_sha256": result["request_sha256"],
              "files": {k: digest(v) for k, v in outputs.items()}}
    directory.mkdir(mode=0o700, exist_ok=False)
    for name, value in outputs.items():
        write_new(directory / name, value)
    write_new(directory / "complete.json", encode(record))
    return record


def parser():
    cmd = argparse.ArgumentParser(description=__doc__)
    modes = cmd.add_subparsers(dest="operation", required=True)
    for op in ("prepare", "encode", "predict"):
        unit = modes.add_parser(op)
        unit.add_argument("request", type=Path)
        unit.add_argument("output", type=Path, help="new private directory")
        unit.add_argument("--chemistry-python", help="trusted Python executable with RDKit")
        if op != "prepare":
            unit.add_argument("--molecular-engine", choices=["batch", "singleton", "projected",
                                                             "population", "population-projected",
                                                             "acquisition-projected", "acquisition-isolated",
                                                             "acquisition-tiled", "acquisition-resident"],
                              help="Established catalogue only. Use the same choice at both steps.")
        if op == "encode":
            unit.add_argument("--molecular-config", required=True, type=Path)
        elif op == "predict":
            unit.add_argument("--library-stability", action="store_true",
                              help="Recompute adaptive Joint Prediction on partial libraries.")
            unit.add_argument("--lead-priority", action="store_true",
                              help="Include relative research priority for the first recovered target.")
            unit.add_argument("--ranking-build", choices=extensions.OPTIONS, default="registered",
                              help="Private model selection. Alternatives are experimental.")
            unit.add_argument("--bridge", type=Path)
            unit.add_argument("--receipt-sha256")
            unit.add_argument("--response-config", type=Path)
            unit.add_argument("--threads", type=int, default=2)
    return cmd


def execute(args):
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError("Use a new output directory.")
    req = Request.parse(checked_json(args.request.read_bytes()), chemistry_python=args.chemistry_python)
    if args.operation == "prepare":
        args.output.mkdir(mode=0o700)
        write_new(args.output / "queries.smi", req.molecules())
        write_new(args.output / "queries.tsv", req.tsv())
        note = {"request_sha256": req.raw_sha256, "input_sha256": digest(req.molecules()),
                "tsv_sha256": digest(req.tsv()), "rows": req.size, "route": req.route}
        write_new(args.output / "prepared.json", encode(note))
        return note
    if args.molecular_engine is not None and req.coverage != "established":
        raise ValueError("This molecular engine is only for the established catalogue.")
    engine = args.molecular_engine or "batch"
    if args.operation == "encode":
        with installation(engine) as runtime:
            seal = encode_established(req, args.molecular_config, args.output, runtime=runtime, engine=engine)
        return {"molecular_receipt_sha256": seal}
    extensions.allowed(req, args.ranking_build)
    if args.library_stability and args.ranking_build != "adaptive":
        raise ValueError("Library stability requires the adaptive Joint Prediction build.")
    if args.lead_priority:
        priority.available(req)
    if req.response != bool(args.response_config):
        raise ValueError("Supply the private response config exactly when response is requested.")
    if req.coverage == "reviewed" and (args.bridge or args.receipt_sha256 is not None):
        raise ValueError("Reviewed inference starts directly from the input molecules.")
    if req.coverage == "established" and (
        args.bridge is None or not re.fullmatch("[a-f0-9]{64}", args.receipt_sha256 or "")
    ):
        raise ValueError("Provide the fresh encoder directory and trusted receipt digest.")
    if not os.environ.get("PBS_JOBID") or not 1 <= args.threads <= int(os.environ.get("THREADS", "1")):
        raise RuntimeError("Use a scheduled worker within its allocation.")
    if req.coverage == "reviewed":
        rows, evidence = run_reviewed(req, args.threads)
    else:
        with installation(engine) as runtime:
            rows, evidence = run_established(req, args.bridge, args.receipt_sha256, args.threads,
                                             runtime=runtime, engine=engine, ranking=args.ranking_build,
                                             lead_priority=args.lead_priority,
                                             library_stability=args.library_stability)
    scorer = None
    if req.response:
        import torch
        torch.set_num_threads(args.threads)
        scorer = response_model(args.response_config, args.chemistry_python)
    result = ranked(req, rows, evidence, scorer)
    return deliver(args.output, result)


def main():
    if not __debug__:
        raise RuntimeError("Validation must remain enabled.")
    if os.name == "posix":
        os.umask(0o077)
    record = execute(parser().parse_args())
    sys.stdout.write(encode(record).decode())


if __name__ == "__main__":
    main()
