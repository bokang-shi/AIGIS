"""Verify the published research examples, optionally reproducing them on private models.

Run with the installed research wheel in an isolated interpreter. The default
uses only the four public request and download pairs from the checkout.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

from aigis.release import __version__
from aigis.release.contracts import SCORES, read_request, verify
from aigis.release.installation import Installation, check_sources, file_sha
from aigis.release.runner import predict
from research.phase20.interface import checked_json, encode, write_new

EXAMPLES = Path(__file__).resolve().parents[1] / "examples/research"
NAMES = ("single", "library", "selective-response", "reviewed")


def compare(reference, actual):
    """Require the same decisions. Allow tiny platform-specific numerical variation."""
    if reference["status"] != actual["status"] or reference["provenance"] != actual["provenance"]:
        raise ValueError("Different eligibility or inference configuration.")
    max_delta = 0.
    for old, new in zip(reference["results"], actual["results"], strict=True):
        if any(old[k] != new[k] for k in ("query_id", "applied", "identity_alert")):
            raise ValueError("Different input association or model route.")
        for a, b in zip(old["targets"], new["targets"], strict=True):
            if any(a[k] != b[k] for k in ("rank", "accession", "response_status")):
                raise ValueError("Different ranking or response availability.")
            for name in (*SCORES, "response_margin"):
                if a[name] is None and b[name] is None:
                    continue
                if a[name] is None or b[name] is None or not math.isclose(
                        a[name], b[name], abs_tol=1e-6, rel_tol=1e-6):
                    raise ValueError(f"Different numerical evidence in {name}.")
                max_delta = max(max_delta, abs(a[name] - b[name]))
    return max_delta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--installation", type=Path, help="also execute the selected private predictions")
    parser.add_argument("--output", type=Path, help="new private result directory for live predictions")
    parser.add_argument("--example", action="append", choices=NAMES, help="select one or more examples")
    args = parser.parse_args()
    if bool(args.installation) != bool(args.output):
        parser.error("Supply --installation and --output together.")
    names = list(dict.fromkeys(args.example or NAMES))
    report = dict(release=__version__, live=bool(args.installation), software=check_sources(), cases={})
    proof = checked_json((EXAMPLES / "outputs/verification.json").read_bytes())["examples"]
    active = Installation.read(args.installation) if args.installation else None
    for name in names:
        source = EXAMPLES / f"{name}.json"
        ref = EXAMPLES / "outputs" / name
        _, req = read_request(source)
        verify(ref, req)
        pin = file_sha(ref / "complete.json")
        if pin != proof[name]["receipt_sha256"]:
            raise ValueError(f"Changed example {name}.")
        if active:
            active.accepts(req)
            if req.coverage == "established" and active.established != "kernel":
                raise ValueError("These examples were produced with the kernel installation.")
        report["cases"][name] = dict(reference_sha256=pin, submitted=req.size)
    if active:
        args.output.mkdir(mode=0o700, exist_ok=False)
        for name in names:
            source, dest = EXAMPLES / f"{name}.json", args.output / name
            ref = EXAMPLES / "outputs" / name
            start = time.monotonic()
            predict(source, dest, args.installation)
            delta = compare(checked_json((ref / "predictions.json").read_bytes()),
                            checked_json((dest / "predictions.json").read_bytes()))
            report["cases"][name].update(actual_sha256=file_sha(dest / "complete.json"),
                                         maximum_score_difference=delta,
                                         seconds=round(time.monotonic() - start, 3))
        write_new(args.output / "smoke.json", encode(report))
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
