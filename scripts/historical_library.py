"""Prepare an ordered library for one historical H voting pass.

Requires the installed research wheel and RDKit. Splitting creates only the
molecular inputs. The private scheduled operator merges them before voting.
No model evaluation, transfer or queue submission takes place in this script.
"""
from __future__ import annotations

import argparse
import csv
import io
import os
import re
from pathlib import Path

from research.phase20.interface import (
    ACCESSION, INDEPENDENT, JOINT, Request, checked_json, digest, encode, write_new,
)

MAX_ROWS = 5_120
MAX_BLOCKS = 32
MAX_INPUT = 1 << 20
PLAN = "historical-library-plan-v1"
POLICIES = ("adaptive", "either")
PEERS = ("ordinary", "atom22")
OPTIONS = ("native", "historical_supply", "historical_either", "starting_order",
           "complete__companions", "W_complete__companions", "admission_complete__companions")


class Library(Request):
    """The longer limit applies only after a separate check of every molecular block."""
    established_limit = MAX_ROWS


def require(valid, message):
    if not valid:
        raise ValueError(message)


def token(value):
    require(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value), "Expected lowercase SHA-256")
    return value


def raw(path, expected=None, *, limit=MAX_INPUT):
    require(path.is_file() and not path.is_symlink() and path.stat().st_size <= limit,
            "Missing, symlinked or oversized input")
    data = path.read_bytes()
    require(len(data) <= limit, "Input exceeds size limit")
    if expected is not None:
        require(digest(data) == token(expected), "File digest mismatch")
    return data


def put(path, data):
    payload = encode(data)
    require(len(payload) <= MAX_INPUT, "JSON exceeds 1 MiB")
    write_new(path, payload)
    return digest(payload)


def parse(data, chemistry_python=None):
    require(data.get("mode") == JOINT and data.get("coverage") == "established"
            and data.get("objective") == "balanced" and data.get("response") is False,
            "Use established Balanced Joint Prediction with response disabled")
    return Library.parse(data, chemistry_python=chemistry_python)


def pieces(data, width):
    require(type(width) is int and 1 <= width <= 160, "Use a molecular width of 1 to 160")
    n = len(data["queries"])
    require(n <= width * MAX_BLOCKS, "This width would exceed 32 molecular blocks")
    for index, start in enumerate(range(0, n, width)):
        stop = min(n, start + width)
        yield index, start, stop, dict(data, mode=INDEPENDENT, queries=data["queries"][start:stop])


def split(source, target, width):
    doc = checked_json(raw(source))
    req = parse(doc)
    blocks = list(pieces(doc, width))
    require(len(encode(doc)) <= MAX_INPUT, "Normalized JSON exceeds 1 MiB")
    target.mkdir(mode=0o700, parents=True)
    request = put(target / "library.json", doc)
    rows = []
    for index, start, stop, part in blocks:
        folder = target / f"block-{index:03d}"
        folder.mkdir(mode=0o700)
        pin = put(folder / "input.json", part)
        rows.append(dict(start=start, stop=stop, sha256=pin))
    return put(target / "split.json", dict(schema="historical-library-split-v1", request=request,
               canonical=digest(req.tsv()), width=width, blocks=rows, rows=req.size))


def item(req, part, start, stop):
    return Request(INDEPENDENT, "established", "balanced", False, req.ids[start:stop],
                   req.smiles[start:stop], digest(encode(part)))


def check_bridge(prefix, receipt, req):
    """Require a previously trusted E receipt and the exact ordered canonical query bytes."""
    book = checked_json(raw(prefix / "receipt.json", token(receipt)))
    key = book["key"]
    require(book["labels"] == 0 and key["held_role"] is None and key["paired"] is False
            and set(book["roles"]) == {"frozen"} and book["molecules"] == req.size
            and key["source"] == digest(req.molecules()),
            "Only a matching fresh, frozen E prefix is accepted")
    spec = key["resources"]
    require(spec["encoding"] == 1 and spec["algorithm"] == "proposal-populations-singleton-v1",
            "Use the isolated fresh encoder")
    pins = book["roles"]["frozen"]
    proof = checked_json(raw(prefix / "frozen/request.json", token(pins["request"])))
    require(proof["mode"] == "frozen" and proof["fold"] is None and proof["count"] == req.size
            and proof["packet"]["file"] == pins["payload"] and proof["verified"]["files"] == 870,
            "Wrong molecular bridge metadata")
    packed = raw(prefix / "frozen/input.npz", token(pins["payload"]), limit=32 << 20)
    require(len(packed) == proof["packet"]["bytes"], "Wrong prefix byte count")
    registry = dict(proof["verified"])
    registry.pop("receipt", None)
    return digest(encode(dict(resources=spec, registry=registry, encoder=book["versions"])))


def validate(path, pin, *, chemistry_python=None):
    plan = checked_json(raw(path, token(pin)))
    require(set(plan) == {"schema", "source", "request", "canonical", "width", "blocks", "policy", "peers"}
            and plan["schema"] == PLAN and plan["policy"] in POLICIES and plan["peers"] in PEERS,
            "Invalid library plan")
    source = Path(plan["source"])
    require(source.is_absolute(), "Use the plan on its preparation host")
    data = checked_json(raw(source, token(plan["request"])))
    req = parse(data, chemistry_python)
    require(req.raw_sha256 == plan["request"] and digest(req.tsv()) == plan["canonical"],
            "Ordered library mismatch")
    require(isinstance(plan["blocks"], list), "Supply an ordered block list")
    checks, bindings = set(), []
    for spec, (_, left, right, part) in zip(plan["blocks"], pieces(data, plan["width"]), strict=True):
        require(set(spec) == {"start", "stop", "bridge", "receipt"}
                and type(spec["start"]) is type(spec["stop"]) is int
                and (spec["start"], spec["stop"]) == (left, right), "Unexpected molecular boundaries")
        prefix = Path(spec["bridge"])
        require(prefix.is_absolute() and prefix.is_dir() and not prefix.is_symlink(), "Invalid E directory")
        receipt = token(spec["receipt"])
        request = item(req, part, left, right)
        checks.add(check_bridge(prefix, receipt, request))
        bindings.append((request, prefix, receipt))
    require(len(checks) == 1, "Mixed encoder environments or resource registries")
    return req, bindings, plan, checks.pop()


def seal(folder, split_digest, receipts, policy, peers):
    folder = folder.resolve(strict=True)
    card = checked_json(raw(folder / "split.json", token(split_digest)))
    require(card["schema"] == "historical-library-split-v1" and policy in POLICIES and peers in PEERS,
            "Unexpected split schema or policy")
    source = folder / "library.json"
    data = checked_json(raw(source, token(card["request"])))
    request = parse(data)
    require(request.size == card["rows"] and digest(request.tsv()) == card["canonical"],
            "The library changed after splitting")
    entries, checks = [], set()
    for receipt, previous, (i, left, right, part) in zip(
            receipts, card["blocks"], pieces(data, card["width"]), strict=True):
        block = folder / f"block-{i:03d}"
        require(previous == dict(start=left, stop=right, sha256=digest(encode(part)))
                and raw(block / "input.json", previous["sha256"]) == encode(part), "Changed input block")
        prefix = block / "prefix"
        require(prefix.is_dir() and not prefix.is_symlink(), "Missing E directory")
        checks.add(check_bridge(prefix, receipt, item(request, part, left, right)))
        entries.append(dict(start=left, stop=right, bridge=str(prefix), receipt=receipt))
    require(len(checks) == 1, "Mixed encoder environments or resource registries")
    doc = dict(schema=PLAN, source=str(source), request=card["request"], canonical=card["canonical"],
               width=card["width"], blocks=entries, policy=policy, peers=peers)
    return put(folder / "plan.json", doc)


def export(plan_path, plan_pin, report_path, report_pin, strategy, output):
    require(strategy in OPTIONS, "Unsupported ranking alternative")
    req, _, plan, platform = validate(plan_path, plan_pin)
    report = checked_json(raw(report_path, token(report_pin)))
    require(report["success"] is True and report["plan"] == plan_pin and report["labels"] == 0,
            "Wrong or unsuccessful library run")
    issued = checked_json(raw(report_path.parent / "orders.json", token(report["orders"]), limit=32 << 20))
    require(issued["schema"] == "historical-library-orders-v1"
            and issued["canonical"] == plan["canonical"] and issued["plan"] == plan_pin
            and issued["registry"] == platform and issued["request"] == req.raw_sha256
            and issued["policy"] == plan["policy"] and issued["peers"] == plan["peers"]
            and issued["mode"] == req.mode and issued["labels"] == 0 and issued["role"] == "fresh",
            "Mismatched library receipt")
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(["query_id", "status", "policy", "peers", "strategy", "rank", "uniprot"])
    for identifier, result in zip(req.ids, issued["results"], strict=True):
        state, strategies = result["status"], result["strategies"]
        require(identifier == result["query_id"] and state in ("eligible", "upstream_only", "overlap_guard")
                and isinstance(strategies, dict), "Missing or reordered results")
        if state == "overlap_guard":
            require(not strategies, "A protected row should have no predictions")
        elif state == "upstream_only":
            require(set(strategies) == {"native", "historical_supply", "historical_either"},
                    "Unexpected specialist prediction")
        else:
            require(set(OPTIONS).issubset(strategies), "Incomplete enabled prediction")
        for values in strategies.values():
            require(type(values) is list and len(values) == len(set(values)) == 10
                    and all(ACCESSION.fullmatch(value) for value in values), "Malformed target list")
        prefix = [identifier, state, plan["policy"], plan["peers"], strategy]
        if strategy not in strategies:
            writer.writerow([*prefix, "", ""])
        else:
            for rank, acc in enumerate(strategies[strategy], 1):
                writer.writerow([*prefix, rank, acc])
    write_new(output, buffer.getvalue().encode())


def main(argv=None):
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    first = commands.add_parser("split")
    first.add_argument("request", type=Path)
    first.add_argument("folder", type=Path)
    first.add_argument("--width", type=int, default=160)
    second = commands.add_parser("seal")
    second.add_argument("folder", type=Path)
    second.add_argument("--split-sha256", required=True)
    second.add_argument("--receipt-sha256", nargs="+", required=True)
    second.add_argument("--policy", choices=POLICIES, required=True)
    second.add_argument("--peers", choices=PEERS, required=True)
    third = commands.add_parser("export")
    third.add_argument("plan", type=Path)
    third.add_argument("report", type=Path)
    third.add_argument("output", type=Path)
    third.add_argument("--plan-sha256", required=True)
    third.add_argument("--report-sha256", required=True)
    third.add_argument("--strategy", choices=OPTIONS, required=True)
    args = parser.parse_args(argv)
    if args.operation == "split":
        print(split(args.request, args.folder, args.width))
    elif args.operation == "seal":
        print(seal(args.folder, args.split_sha256, args.receipt_sha256, args.policy, args.peers))
    else:
        export(args.plan, args.plan_sha256, args.report, args.report_sha256, args.strategy, args.output)


if __name__ == "__main__":
    main()
