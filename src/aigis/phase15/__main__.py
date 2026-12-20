"""Rank ten protein targets per molecule with full Phase XV research models."""

import argparse
import json
import os
from pathlib import Path
import sys

from .predictor import CONFIGURATIONS, Predictor


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--root",
        type=Path,
        default=os.getenv("AIGIS_ROOT"),
        help="Private AIGIS resource root",
    )
    p.add_argument(
        "--native", type=Path, help="Compiled kernel directory (AIGIS_NATIVE)"
    )
    p.add_argument(
        "--nomination-python",
        type=Path,
        help="Second interpreter (AIGIS_NOMINATION_PYTHON)",
    )
    p.add_argument("--w-cache", type=Path, help="Verified optional graph cache")
    p.add_argument(
        "--configuration", choices=CONFIGURATIONS, default="specific_witness"
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=128)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--smiles", action="append", help="Repeat for several molecules"
    )
    source.add_argument("--input", type=Path, help="One SMILES per line, no header")
    p.add_argument(
        "--output", type=Path, help="New JSON Lines output file, defaults to stdout"
    )
    a = p.parse_args(argv)
    if a.root is None:
        p.error("Set AIGIS_ROOT or pass --root")
    if a.threads < 1 or a.batch_size < 1:
        p.error("--threads and --batch-size must be positive")
    if a.output and a.output.exists():
        p.error(f"Output already exists: {a.output}")
    return a


def main(argv=None):
    args = parse(argv)
    if args.input:
        queries = [
            q.strip() for q in args.input.read_text(encoding="utf-8-sig").splitlines()
        ]
    else:
        queries = [q.strip() for q in args.smiles]
    if not queries or not all(queries):
        raise ValueError("Please supply one non-empty SMILES per record.")
    model = Predictor(
        args.root,
        native=args.native,
        nomination_python=args.nomination_python,
        configuration=args.configuration,
        w_cache=args.w_cache,
        threads=args.threads,
        device=args.device,
    )
    # A failed job leaves a clearly named partial file. Completed results are never replaced.
    tmp = args.output.with_name(args.output.name + ".partial") if args.output else None
    out = tmp.open("x", encoding="utf-8", newline="\n") if tmp else sys.stdout
    try:
        n = 0
        for n, row in enumerate(
            model.predict_many(queries, batch_size=args.batch_size), 1
        ):
            item = {"query_number": n, "smiles": queries[n - 1], **row}
            print(json.dumps(item, allow_nan=False), file=out, flush=True)
        if n != len(queries):
            raise RuntimeError(f"Expected {len(queries)} predictions, got {n}.")
    finally:
        if tmp:
            out.close()
    if tmp:
        os.link(tmp, args.output)
        tmp.unlink()


if __name__ == "__main__":
    main()
