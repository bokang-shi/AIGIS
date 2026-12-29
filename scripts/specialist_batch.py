"""Prepare private operator requests or verify and export a completed specialist run.

No network, model execution or scheduler submission. Paths in the plan are
absolute on the operator host, so create the plan there. Keep outputs private.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
from pathlib import Path

IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
ACCESSION = re.compile(r"[A-Z0-9]{6}(?:[A-Z0-9]{4})?")
MODELS = ("kernel", "agreement", "historical")
STRATEGIES = ("native", "starting_order", "complete__companions",
              "admission_complete__companions", "W_complete__companions")
FROZEN_LEADER = "admission_companions"
MODES = ("Independent Prediction", "Joint Prediction")
INDEX = Path(__file__).resolve().parents[1] / "docs" / "specialist-operator.json"


def require(valid, detail):
    if not valid:
        raise ValueError(detail)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def decode(data):
    def checked(pairs):
        values = dict(pairs)
        require(len(pairs) == len(values), "Repeated field")
        return values
    return json.loads(data, object_pairs_hook=checked)


def read(path, expected=None, *, max_size=8 << 20):
    require(path.is_file() and path.stat().st_size <= max_size, "Missing or oversized file")
    data = path.read_bytes()
    if expected is not None:
        require(expected == digest(data), "Digest mismatch")
    return decode(data)


def save(path, data):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    print(f"{digest(data)}  {path.name}")


def request(doc, model):
    """Check the transport schema. The installed RDKit worker checks chemistry."""
    require(set(doc) == {"queries", "mode", "coverage", "objective", "response"}
            and doc["mode"] in MODES and doc["coverage"] == "established"
            and doc["objective"] == "balanced" and doc["response"] is False,
            "Use established Balanced requests with response disabled")
    n = 160 if model == "historical" else 512
    rows = doc["queries"]
    require(type(rows) is list and (2 if doc["mode"] == MODES[1] else 1) <= len(rows) <= n,
            "Invalid number of molecules")
    ids = set()
    for q in rows:
        require(type(q) is dict and set(q) == {"query_id", "smiles"}
                and type(q["smiles"]) is str and q["smiles"].strip()
                and type(q["query_id"]) is str and IDENTIFIER.fullmatch(q["query_id"])
                and q["query_id"] not in ids, "Invalid or duplicate query")
        ids.add(q["query_id"])
    payload = json.dumps(doc, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n"
    return digest(payload.encode())


def prepare(args):
    old = args.model == "historical"
    require(1 <= len(args.inputs) <= 512, "Supply 1 to 512 requests")
    require(len(args.bridge) == (len(args.inputs) if old else 0), "Supply one E bridge per H request")
    require(not (old and args.accelerated), "The acceleration switch is for the guarded CPU models")
    entries = []
    for i, p in enumerate(args.inputs):
        source = p.resolve(strict=True)
        require(source.stat().st_size <= 1 << 20, "Request size limit is 1 MiB")
        raw = source.read_bytes()
        doc = decode(raw)
        request(doc, args.model)
        row = dict(source=str(source), sha256=digest(raw))
        if old:
            directory, pin = args.bridge[i]
            prefix = Path(directory).resolve(strict=True)
            book = read(prefix / "receipt.json", pin)
            require(book["labels"] == 0 and set(book["roles"]) == {"frozen"}
                    and book["key"]["held_role"] is None and book["key"]["paired"] is False
                    and book["molecules"] == len(doc["queries"]), "Wrong E prefix")
            row.update(bridge=str(prefix), receipt_sha256=pin)
        entries.append(row)
    plan = dict(model=args.model, accelerated=args.accelerated, requests=entries)
    data = (json.dumps(plan, ensure_ascii=True, sort_keys=True, indent=2) + "\n").encode()
    require(len(data) <= 1 << 20, "Plan exceeds 1 MiB")
    save(args.output, data)


def checked_result(root, pins, relative):
    expected = pins[relative]
    require(type(expected) is str and re.fullmatch(r"[0-9a-f]{64}", expected), "Missing result digest")
    path = (root / relative).resolve(strict=True)
    require(path.is_relative_to(root), "Result path outside the job")
    return read(path, expected)


def load_partners(axis_path, companion_path, index):
    """Read the two exact operator tables and translate the directed pairs to accessions."""
    import numpy as np

    def checked(path, expected):
        require(path.is_file() and path.stat().st_size <= 1 << 20, "Missing or oversized partner asset")
        data = path.read_bytes()
        require(digest(data) == expected, "Wrong partner asset")
        return np.load(io.BytesIO(data), allow_pickle=False)

    with checked(axis_path, index["frozen_leader"]["axis"]) as axis:
        ids = axis["legacy_acc"]
        ok = axis["legacy_ok"]
    with checked(companion_path, index["admission"]["companion_ledger"]) as book:
        partners = book["companions"]
    require(ids.shape == ok.shape == (2637,) and ids.dtype.kind == "U" and ok.dtype.kind == "b"
            and ok.sum() == len(set(ids[ok])) == index["catalogue"]
            and all(ACCESSION.fullmatch(acc) for acc in ids[ok]), "Wrong specialist axis")
    require(partners.shape == (2637, 3) and partners.dtype.kind == "i"
            and ((partners >= -1) & (partners < len(ids))).all()
            and not (partners == np.arange(len(ids))[:, None]).any()
            and not ((partners[:, :-1] < 0) & (partners[:, 1:] >= 0)).any(),
            "Invalid partner positions")
    result = {}
    for i in np.flatnonzero(ok):
        positions = partners[i, :2]
        positions = positions[positions >= 0]
        require(ok[positions].all() and len(positions) == len(set(positions)), "Unsupported partner")
        result[str(ids[i])] = list(map(str, ids[positions]))
    return result


def add_partners(order, partners):
    """Keep the first target. Insert up to two companions ahead of surviving lower ranks."""
    require(isinstance(order, list) and len(order) == len(set(order)) == 10
            and all(target in partners for target in order), "Expected ten supported positions")
    first = order[0]
    return list(dict.fromkeys([first, *partners[first], *order[1:]]))[:10]


def frozen_leader(known, partners):
    """Cross-check an emitted strategy before constructing one additional, leader-preserving export."""
    current = known["starting_order"]
    candidate = known["admission"]
    require(candidate[:5] == current[:5], "Unexpected admission change in protected positions")
    require(add_partners(known["admission_complete"], partners) == known["admission_complete__companions"],
            "Companions disagree with the sealed native calculation")
    order = add_partners(candidate, partners)
    require(order[0] == current[0], "The leader changed")
    return order


def check_screen(issue, index):
    """Require the stock identity check before adding the directed partners."""
    proof = issue["details"]
    check = proof["companion_screen"]
    require(proof["companions"]["ledger"] == index["admission"]["companion_ledger"]
            and check["index"] == index["identity"]["sha256"]
            and check["source"] == index["identity"]["source_ligands"]
            and check["related"] == index["identity"]["expanded_rows"]
            and check["passed"] >= issue["eligible"] > 0, "Wrong or incomplete companion screen")


def audit(args):
    index = read(INDEX)
    plan = read(args.plan, args.plan_sha256, max_size=1 << 20)
    model = plan["model"]
    require(model in MODELS and (args.strategy != "W_complete__companions" or model == "historical"),
            "Incompatible strategy")
    axis, book = getattr(args, "axis", None), getattr(args, "companions", None)
    if args.strategy == FROZEN_LEADER:
        require(axis and book, "Supply the approved --axis and --companions files")
        partners = load_partners(axis, book, index)
    else:
        require(not axis and not book, "Extra tables are only for admission_companions")
        partners = None
    root = args.result.resolve(strict=True)
    receipt = read(root / "report.json", args.report_sha256)
    require(receipt["success"] is True and receipt["wheel"] == index["wheel"]
            and receipt["release"] == index["operator"][:16] and receipt["anchor"] == index["anchor"],
            "Wrong or unsuccessful worker")
    pins = receipt["files"]
    completion = checked_result(root, pins, "batch/complete.json")
    require(completion["model"] == model and completion["verified"] is True
            and completion["anchor"] == index["anchor"], "Incomplete batch")
    output = io.StringIO(newline="")
    tsv = csv.writer(output, delimiter="\t", lineterminator="\n")
    tsv.writerow(("request", "query_id", "model", "mode", "strategy", "status", "rank", "accession"))
    rows = ranked = 0
    for i, (job, item) in enumerate(zip(plan["requests"], completion["records"], strict=True)):
        label = f"r{i:04d}"
        require(item["tag"] == label and job["sha256"] == item["request"], "Unexpected request order")
        request_path = Path(job["source"])
        require(request_path.is_absolute(), "Missing source location")
        original = read(request_path, job["sha256"], max_size=1 << 20)
        key = request(original, model)
        result_path = f"batch/{label}/orders.json"
        result = checked_result(root, pins, result_path)
        issue = checked_result(root, pins, f"batch/{label}/issue.json")
        phase_path = f"batch/{label}/phase.json"
        phase = checked_result(root, pins, phase_path)
        require(phase["model"] == model and phase["mode"] == original["mode"]
                and phase["request_sha256"] == key and pins[phase_path] == issue["current"],
                "Molecular stage does not match")
        if model == "historical":
            require(phase["details"]["bridge"] == job["receipt_sha256"], "Historical prefix mismatch")
        if model == "historical" and original["mode"] == MODES[1]:
            joint_path = f"batch/{label}/supply.json"
            joint = checked_result(root, pins, joint_path)
            require(pins[joint_path] == issue["supply"] and joint["parent"] == pins[phase_path],
                    "Joint stage does not match")
        else:
            require(issue["supply"] is None, "Unexpected Joint supply")
        require(issue["verified"] is True and issue["labels"] == 0
                and item["orders"] == pins[result_path] == issue["orders"]
                and key == issue["request_sha256"] == result["request_sha256"]
                and original["mode"] == result["mode"] == item["mode"]
                and result["model"] == model and result["schema"] == "aigis-private-specialists-v1"
                and result["coverage"] == "established" and result["axis_size"] == 2117
                and result["objective"] == "balanced" and result["role"] == "fresh",
                "Wrong output scope or request")
        if partners is not None and issue["eligible"]:
            check_screen(issue, index)
        count = 0
        for original_row, row in zip(original["queries"], result["results"], strict=True):
            q = original_row["query_id"]
            status = row["status"]
            known = row["strategies"]
            require(q == row["query_id"] and status in ("overlap_guard", "upstream_only", "eligible"),
                    "Unexpected output identifier or status")
            require((not known) if status == "overlap_guard" else ("native" in known),
                    "Identity guard mismatch")
            active = status == "eligible" or (args.strategy == "native" and status == "upstream_only")
            supplied = args.strategy if partners is None else "admission"
            require((supplied in known) == active, "Unsupported strategy emitted or missing")
            targets = known.get(supplied, [])
            if partners is not None and active:
                targets = frozen_leader(known, partners)
            require(type(targets) is list and len(set(targets)) == len(targets) == (10 if active else 0)
                    and all(ACCESSION.fullmatch(value) for value in targets), "Invalid target order")
            count += int(status == "eligible")
            rows += 1
            ranked += int(active)
            key_fields = (label, q, model, original["mode"], args.strategy, status)
            if targets:
                for rank, accession in enumerate(targets, 1):
                    tsv.writerow((*key_fields, rank, accession))
            else:
                tsv.writerow((*key_fields, "", ""))
        require(count == issue["eligible"] and issue["rows"] == item["size"] == len(original["queries"]),
                "Inconsistent row count")
    require(rows > 0, "Empty result")
    print(f"Verified {rows} rows, {ranked} issued for {args.strategy}")
    if args.output:
        save(args.output, output.getvalue().encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    p = commands.add_parser("prepare", help="Create a new plan without launching the worker")
    p.add_argument("output", type=Path)
    p.add_argument("inputs", type=Path, nargs="+")
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--accelerated", action="store_true")
    p.add_argument("--bridge", nargs=2, action="append", default=[], metavar=("PATH", "SHA256"))
    a = commands.add_parser("audit", help="Validate a completed plan and optionally export selected ranks")
    a.add_argument("plan", type=Path)
    a.add_argument("result", type=Path)
    a.add_argument("--plan-sha256", required=True)
    a.add_argument("--report-sha256", required=True)
    a.add_argument("--strategy", choices=(*STRATEGIES, FROZEN_LEADER), required=True)
    a.add_argument("--axis", type=Path, help="Approved accession axis for admission_companions")
    a.add_argument("--companions", type=Path, help="Approved partner ledger for admission_companions")
    a.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.operation == "prepare":
        prepare(args)
    else:
        audit(args)


if __name__ == "__main__":
    main()
