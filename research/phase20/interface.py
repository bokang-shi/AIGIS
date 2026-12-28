"""Typed private research requests. Public web forms must not provide worker settings."""
from __future__ import annotations

from dataclasses import dataclass
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import subprocess

INDEPENDENT = "Independent Prediction"
JOINT = "Joint Prediction"
CATALOGUES = {"established": 2117, "reviewed": 20429}
ROUTES = {
    ("established", INDEPENDENT, "balanced"): "balanced",
    ("established", INDEPENDENT, "recovery"): "recovery",
    ("established", JOINT, "balanced"): "joint",
    ("reviewed", INDEPENDENT, "balanced"): "balanced",
    ("reviewed", INDEPENDENT, "recovery"): "recovery",
    ("reviewed", INDEPENDENT, "selective"): "selective",
    ("reviewed", JOINT, "balanced"): "tail",
    ("reviewed", JOINT, "recovery"): "consensus",
}
FIELDS = {"mode", "coverage", "objective", "queries", "response"}
VERSION = "aigis-research-20.1"
HERE = Path(__file__).resolve().parent
IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
ACCESSION = re.compile(r"[A-Z0-9]{6}(?:[A-Z0-9]{4})?")
NOTICE = ("Research ranking of candidate human proteins. Unlabelled interactions are unknown. "
          "Response margins are separate, uncalibrated evidence for comparing measured signs. "
          "No score is a measured affinity or binding probability.")


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def checked_json(payload: bytes) -> dict:
    def unique(pairs):
        z = dict(pairs)
        if len(z) != len(pairs):
            raise ValueError("Repeated JSON field.")
        return z

    def invalid(_):
        raise ValueError("Nonfinite JSON number.")

    value = json.loads(payload.decode("utf-8"), object_pairs_hook=unique, parse_constant=invalid)
    if not isinstance(value, dict):
        raise ValueError("Expected one JSON object.")
    return value


def encode(payload: dict) -> bytes:
    return (json.dumps(payload, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def write_new(path: Path, raw: bytes):
    """Keep research material private and refuse to overwrite a previous result."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(raw)


@dataclass(frozen=True)
class Request:
    established_limit = 160

    mode: str
    coverage: str
    objective: str
    response: bool
    ids: tuple[str, ...]
    smiles: tuple[str, ...]
    raw_sha256: str

    @property
    def route(self) -> str:
        return ROUTES[self.coverage, self.mode, self.objective]

    @property
    def size(self) -> int:
        return len(self.ids)

    def molecules(self) -> bytes:
        return ("\n".join(self.smiles) + "\n").encode("ascii")

    def tsv(self) -> bytes:
        return ("query_id\tsmiles\n" + "".join(
            f"{i}\t{s}\n" for i, s in zip(self.ids, self.smiles, strict=True)
        )).encode("ascii")

    @classmethod
    def parse(cls, payload: dict, *, chemistry_python: str | None = None) -> Request:
        if type(payload) is not dict or set(payload) != FIELDS:
            raise ValueError("Unknown or missing request fields.")
        mode, coverage, objective = (payload[k] for k in ("mode", "coverage", "objective"))
        if not all(isinstance(v, str) for v in (mode, coverage, objective)):
            raise ValueError("Expected a named mode, coverage and objective.")
        if (coverage, mode, objective) not in ROUTES or type(payload["response"]) is not bool:
            raise ValueError("Unsupported profile or response flag.")
        rows = payload["queries"]
        if type(rows) is not list or not rows or (mode == JOINT and len(rows) < 2):
            raise ValueError("Supply at least one query, or at least two for Joint Prediction.")
        if coverage == "established" and len(rows) > cls.established_limit:
            raise ValueError(f"This established encoder accepts at most {cls.established_limit} rows. "
                             "Do not split a Joint library.")
        ids, smiles = [], []
        for row in rows:
            if type(row) is not dict or set(row) != {"query_id", "smiles"}:
                raise ValueError("Use only query_id and smiles for each row.")
            key, text = row["query_id"], row["smiles"]
            if not isinstance(key, str) or not IDENTIFIER.fullmatch(key):
                raise ValueError("Unsafe or missing query identifier.")
            if not isinstance(text, str) or not text:
                raise ValueError("Missing molecular input.")
            ids.append(key)
            smiles.append(text)
        if len(set(ids)) != len(ids):
            raise ValueError("Repeated query identifier.")
        if chemistry_python:
            call = subprocess.run([chemistry_python, "-B", str(HERE / "molecules.py")],
                                  input=json.dumps(smiles).encode(), capture_output=True)
            if call.returncode:
                raise ValueError("Molecular validation failed in the worker.")
            canonical = json.loads(call.stdout)
        else:
            from .molecules import canonical as normalize
            canonical = normalize(smiles)
        if (not isinstance(canonical, list) or len(canonical) != len(ids)
                or any(not isinstance(s, str) or not s or "." in s or
                       any(not 33 <= ord(x) <= 126 for x in s) for s in canonical)):
            raise ValueError("Invalid response from the chemistry worker.")
        if mode == JOINT and len(set(canonical)) < 2:
            raise ValueError("Joint Prediction requires distinct molecules.")
        return cls(mode, coverage, objective, payload["response"], tuple(ids), tuple(canonical),
                   digest(encode(payload)))


def ranked(req: Request, rows: list[dict], provenance: dict, scorer=None) -> dict:
    """Validate identity, rank alignment and missingness before attaching response evidence."""
    if len(rows) != req.size:
        raise ValueError("Missing prediction rows.")
    clean = []
    targets = []
    for key, row in zip(req.ids, rows, strict=True):
        if row.get("query_id") != key or type(row.get("identity_alert")) is not bool:
            raise ValueError("Mismatched rows or missing overlap status.")
        entries = row["targets"]
        names = [t["accession"] for t in entries]
        if (len(names) != 10 or len(set(names)) != 10 or
                any(not isinstance(x, str) or not ACCESSION.fullmatch(x) for x in names) or
                [x["rank"] for x in entries] != list(range(1, 11))):
            raise ValueError("Expected ten distinct, ordered human protein accessions.")
        targets.append(names)
        clean.append({"query_id": key, "identity_alert": row["identity_alert"],
                      "applied": row["applied"], "evidence": dict(row["evidence"]),
                      "targets": [{"rank": j + 1, "accession": name, "evidence": dict(t["evidence"])}
                                  for j, (name, t) in enumerate(zip(names, entries, strict=True))]})
    if req.response and scorer is None:
        raise ValueError("The optional response model has not been provisioned.")
    values = scorer.annotate(req.smiles, targets) if req.response else [[None] * 10 for _ in clean]
    for row, scores in zip(clean, values, strict=True):
        for entry, value in zip(row["targets"], scores, strict=True):
            if not req.response:
                status = "not_requested"
            elif row["identity_alert"]:
                status, value = "overlap_guard", None
            elif value is None:
                status = "outside_response_axis"
            elif isinstance(value, bool) or not math.isfinite(value):
                raise ValueError("Invalid response score.")
            else:
                status = "available"
            entry.update(response_margin=value, response_status=status)
    result = dict(schema=VERSION, architecture="1.0", development=True, mode=req.mode,
                  coverage=req.coverage, catalogue=CATALOGUES[req.coverage], objective=req.objective,
                  request_sha256=req.raw_sha256, canonical_input_sha256=digest(req.tsv()),
                  response_model="shift_odds" if req.response else None, delivery=req.route,
                  provenance=provenance, notice=NOTICE, results=clean)
    encode(result)
    return result


def download(data: dict) -> bytes:
    """Export a stable, one-row-per-nomination TSV with an explicit missingness column."""
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, delimiter="\t", lineterminator="\n")
    writer.writerow(["query_id", "mode", "coverage", "objective", "applied", "identity_alert",
                     "rank", "accession", "response_margin", "response_status", "evidence_json"])
    for row in data["results"]:
        for entry in row["targets"]:
            writer.writerow([row["query_id"], data["mode"], data["coverage"], data["objective"],
                             row["applied"], int(row["identity_alert"]), entry["rank"], entry["accession"],
                             entry["response_margin"], entry["response_status"],
                             json.dumps(entry["evidence"], sort_keys=True, allow_nan=False)])
    return buffer.getvalue().encode("utf8")
