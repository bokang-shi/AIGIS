"""One public request contract and verified, self-describing result folders."""
from __future__ import annotations

import csv
from dataclasses import replace
import io
import json
import math
from pathlib import Path

from research.phase20.direct import KernelRequest
from research.phase20.interface import (
    ACCESSION, CATALOGUES, IDENTIFIER, INDEPENDENT, JOINT, Request,
    checked_json, digest, encode, write_new,
)

from . import __version__, response_guard
from .installation import ASSETS, ENGINE, SHA

SCHEMA = "aigis-research-v1"
MAX_BYTES = 1_048_576
MAX_QUERIES = 512
MAX_SMILES = 1_024
SCORES = ("retrieval_score", "molecular_score", "ranking_score", "selection_score")
PROFILES = (
    ("established", INDEPENDENT, "balanced"),
    ("established", INDEPENDENT, "selective"),
    ("established", JOINT, "balanced"),
    ("established", JOINT, "selective"),
    ("reviewed", INDEPENDENT, "balanced"),
    ("reviewed", INDEPENDENT, "selective"),
    ("reviewed", JOINT, "balanced"),
)
EVIDENCE = {
    "retrieval_score": "Normalised protein posterior on the established catalogue.",
    "molecular_score": "Target mass from the calibrated molecular offers before sharing.",
    "ranking_score": "Target mass after any library sharing, before Selective ordering.",
    "selection_score": "Selective priority for unprotected ranks. Higher is preferred.",
    "response_margin": "Optional standardised measured-response contrast, separate from retrieval.",
    "missing": "Null means unavailable or inapplicable. Reviewed inference returns ordinal ranks.",
    "interpretation": "These scores are neither binding probabilities nor measured affinities.",
}


def parse(payload: dict) -> Request:
    if type(payload) is not dict or tuple(payload.get(k) for k in
            ("coverage", "mode", "objective")) not in PROFILES:
        raise ValueError("Unsupported coverage, mode or objective.")
    rows = payload.get("queries")
    if type(rows) is not list or not 1 <= len(rows) <= MAX_QUERIES:
        raise ValueError(f"Supply 1 to {MAX_QUERIES} rows. Do not split a Joint library.")
    for row in rows:
        if (type(row) is not dict or type(row.get("smiles")) is not str
                or len(row["smiles"]) > MAX_SMILES):
            raise ValueError(f"Use a SMILES string of at most {MAX_SMILES} characters per row.")
    reader = KernelRequest if payload["coverage"] == "established" else Request
    return reader.parse(payload)


def read_request(path: Path):
    if path.stat().st_size > MAX_BYTES:
        raise ValueError("A research request may contain at most 1 MiB of JSON.")
    data = checked_json(path.read_bytes())
    return data, parse(data)


def _profile(request: Request) -> dict:
    return dict(mode=request.mode, coverage=request.coverage, objective=request.objective,
                response=request.response, request_sha256=request.raw_sha256,
                canonical_input_sha256=digest(request.tsv()), submitted=request.size)


def _commit(folder: Path, items: dict[str, bytes], kind: str, request: Request) -> dict:
    receipt = dict(schema=SCHEMA, release=__version__, kind=kind, **_profile(request),
                   files={name: digest(raw) for name, raw in items.items()})
    folder.mkdir(mode=0o700, exist_ok=False)
    for name, raw in items.items():
        write_new(folder / name, raw)
    write_new(folder / "complete.json", encode(receipt))
    return receipt


def prepare(request: Request, folder: Path) -> dict:
    """Canonicalise inputs without consulting target, model or evaluation assets."""
    items = {"queries.smi": request.molecules(), "queries.tsv": request.tsv()}
    return _commit(folder, items, "prepared", request)


def _table(header, data):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
    writer.writerow(header)
    writer.writerows(data)
    return stream.getvalue().encode("utf8")


def _compact(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))


def exports(result: dict) -> dict[str, bytes]:
    keys = ("rank", "accession", *SCORES, "response_margin", "response_status")
    header = ["query_id", "mode", "coverage", "objective", "applied", "identity_alert",
              *keys, "query_evidence_json", "target_evidence_json"]
    rows = ([row["query_id"], result["mode"], result["coverage"], result["objective"],
             row["applied"], int(row["identity_alert"]), *(t[k] for k in keys),
             _compact(row["evidence"]), _compact(t["evidence"])]
            for row in result["results"] for t in row["targets"])
    status = ((s["query_id"], s["state"]) for s in result["status"])
    return {"predictions.json": encode(result),
            "targets.tsv": _table(header, rows),
            "status.tsv": _table(["query_id", "state"], status)}


def _finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def _validate(result: dict, profile: dict, *, allow_guard=True):
    if any(result[k] != profile[k] for k in (
            "mode", "coverage", "objective", "response", "request_sha256",
            "canonical_input_sha256", "submitted")):
        raise ValueError("The result and request receipt do not agree.")
    established = result["coverage"] == "established"
    historical = result.get("delivery") == "historical_h"
    if historical:
        from .provider import check_historical
        check_historical(result)
        if result["release"] not in {__version__, "1.2.2rc1", "1.2.1", "1.2.0", "1.1.1", "1.1.0", "1.0.0"}:
            raise ValueError("Unsupported historical receipt.")
    if (result["catalogue"] != CATALOGUES[result["coverage"]]
            or result["schema"] != SCHEMA or result["release"] != profile.get("release", __version__)
            or result["architecture"] != "1.0" or result["development"] is not True
            or result["engine_sha256"] != ENGINE or result["assets_sha256"] != ASSETS
            or result["score_semantics"] != EVIDENCE
            or result["response_model"] != ("shift_odds" if result["response"] else None)):
        raise ValueError("Unexpected predictor, catalogue or response model.")
    guarded = response_guard.check_stamp(result)
    if guarded and not allow_guard:
        raise ValueError("Response training provenance belongs to the delivery step.")
    statuses = result["status"]
    allowed = {"issued", "overlap_guard"} if established else {"issued", "issued_with_alert"}
    if historical:
        allowed.update(("upstream_only", "not_issued"))
    keys = [s["query_id"] for s in statuses]
    if (len(keys) != len(set(keys)) or len(keys) != profile["submitted"]
            or any(not IDENTIFIER.fullmatch(k) for k in keys)
            or any(s["state"] not in allowed for s in statuses)):
        raise ValueError("Each submitted identifier needs one release decision.")
    released = [s for s in statuses if s["state"] in ("issued", "issued_with_alert")]
    for status, row in zip(released, result["results"], strict=True):
        if (row["query_id"] != status["query_id"]
                or row["identity_alert"] is not (status["state"] == "issued_with_alert")
                or not IDENTIFIER.fullmatch(row["applied"])):
            raise ValueError("Unexpected order, identity flag or model route.")
        known_input = response_guard.marker(row, response_guard.INPUT, guarded and not row["identity_alert"])
        targets = row["targets"]
        if len(targets) != 10 or len({t["accession"] for t in targets}) != 10:
            raise ValueError("Expected ten distinct targets per released row.")
        for rank, item in enumerate(targets, 1):
            if type(item["rank"]) is not int or item["rank"] != rank or not ACCESSION.fullmatch(item["accession"]):
                raise ValueError("Invalid protein accession or rank.")
            for field in SCORES:
                value = item[field]
                selective = field == "selection_score"
                expected = established and not historical and (not selective or result["objective"] == "selective" and rank > 3)
                if expected and (not _finite(value) or not selective and not 0 <= value <= 1):
                    raise ValueError("Missing or invalid ranking evidence.")
                if not expected and value is not None:
                    raise ValueError("This profile does not provide this score.")
            margin = item["response_margin"]
            known_pair = response_guard.marker(item, response_guard.PAIR, known_input)
            state = ("not_requested" if not result["response"] else
                     "overlap_guard" if row["identity_alert"] else
                     "training_pair" if known_pair else
                     "outside_response_axis" if margin is None else "available")
            if (item["response_status"] != state or
                    (state == "available" and not _finite(margin)) or
                    (state != "available" and margin is not None)):
                raise ValueError("Unexplained response evidence or missingness.")


def deliver(result: dict, request: Request, folder: Path) -> dict:
    """Publish a fresh result only after all checks. No output directory is reused."""
    profile = _profile(request)
    if result["coverage"] == "reviewed":
        result["status"] = [dict(query_id=r["query_id"],
                                 state="issued_with_alert" if r["identity_alert"] else "issued")
                            for r in result["results"]]
        for row in result["results"]:
            for entry in row["targets"]:
                entry.update(dict.fromkeys(SCORES))
    if tuple(s["query_id"] for s in result["status"]) != request.ids:
        raise ValueError("The prediction worker returned different inputs.")
    result.update(schema=SCHEMA, release=__version__, engine_sha256=ENGINE, assets_sha256=ASSETS,
                  response=request.response, score_semantics=EVIDENCE, submitted=request.size)
    _validate(result, profile, allow_guard=False)
    if response_guard.apply(result, request):
        _validate(result, profile)
    return _commit(folder, exports(result), "predictions", request)


def verify(folder: Path, request: Request | None = None) -> dict:
    """Check completion, hashes and cross-format agreement without loading trained models."""
    completion = folder / "complete.json"
    if completion.is_symlink() or not completion.is_file():
        raise ValueError("Missing or indirect completion receipt.")
    receipt = checked_json(completion.read_bytes())
    kind = receipt["kind"]
    expected = {"prepared": {"queries.smi", "queries.tsv"},
                "predictions": {"predictions.json", "status.tsv", "targets.tsv"}}
    if (receipt["schema"] != SCHEMA or receipt["release"] not in {__version__, "1.2.2rc1", "1.2.1", "1.2.0", "1.1.1", "1.1.0", "1.0.0", "1.0.0rc1"}
            or kind not in expected or set(receipt["files"]) != expected[kind]
            or tuple(receipt[k] for k in ("coverage", "mode", "objective")) not in PROFILES
            or type(receipt["response"]) is not bool or type(receipt["submitted"]) is not int
            or not 1 <= receipt["submitted"] <= MAX_QUERIES
            or not SHA.fullmatch(receipt["canonical_input_sha256"])
            or not SHA.fullmatch(receipt["request_sha256"])):
        raise ValueError("Not a complete, supported research result.")
    if request is not None and any(receipt[k] != v for k, v in _profile(request).items()):
        raise ValueError("This result belongs to a different request.")
    data = {}
    for name, pin in receipt["files"].items():
        path = folder / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Missing or indirect result file {name}.")
        raw = path.read_bytes()
        if digest(raw) != pin:
            raise ValueError(f"Changed result file {name}.")
        data[name] = raw
    if kind == "prepared":
        rows = data["queries.tsv"].decode("ascii").splitlines()
        inputs = [s.split("\t") for s in rows[1:]]
        if (digest(data["queries.tsv"]) != receipt["canonical_input_sha256"]
                or not rows or rows[0] != "query_id\tsmiles" or len(inputs) != receipt["submitted"]
                or any(len(row) != 2 or not IDENTIFIER.fullmatch(row[0]) for row in inputs)
                or b"".join((row[1] + "\n").encode() for row in inputs) != data["queries.smi"]):
            raise ValueError("Prepared inputs are inconsistent.")
    else:
        result = checked_json(data["predictions.json"])
        _validate(result, receipt)
        if request is not None:
            if result.get("delivery") == "historical_h":
                from .provider import method
                if result["provenance"]["method"] != method(request):
                    raise ValueError("This specialist does not match the submitted library.")
            statuses = result["status"]
            if tuple(row["query_id"] for row in statuses) != request.ids:
                raise ValueError("The result identifies different input rows.")
            if request.coverage == "established":
                active = [i for i, row in enumerate(statuses) if row["state"] == "issued"]
                issued = replace(request, ids=tuple(request.ids[i] for i in active),
                                 smiles=tuple(request.smiles[i] for i in active))
                if result.get("issued_input_sha256") != digest(issued.tsv()):
                    raise ValueError("Issued inputs differ from the submitted request.")
        if exports(result) != data:
            raise ValueError("Predictions and downloads disagree.")
    return receipt
