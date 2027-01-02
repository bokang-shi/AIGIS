"""Optional, operator-provisioned historical H and scheduled Reviewed prediction.

Only a local operator can bind a driver. Molecule requests contain no executable,
path, scheduler setting, model identifier or credentials.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from research.phase20.interface import (
    ACCESSION, CATALOGUES, INDEPENDENT, JOINT, checked_json, digest, encode, write_new,
)

from . import __version__
from .contracts import SCORES, _profile, _validate, deliver, read_request, verify
from .installation import SHA, check_sources, file_sha

H_PROFILES = {
    "independent": ("h_ordered", 1),
    "joint": ("h_joint", 10),
    "atom22": ("h_joint_22", 10),
    "community": ("h_community_ordered", 3),
}
STATUSES = {"eligible", "overlap_guard", "upstream_only", "not_issued"}


def method(request):
    """Choose before inference. The actual worker can still refuse a library."""
    if request.coverage == "reviewed":
        return "reviewed"
    if request.objective != "balanced" or request.response or request.size > 160:
        raise ValueError("The admission component requires Established Balanced, 1–160 rows and response off.")
    if request.mode == INDEPENDENT:
        return "independent"
    owners = len(set(request.smiles))
    return _joint_method(owners)


def _joint_method(owners):
    return "community" if owners >= 29 else "atom22" if owners >= 23 else "joint"


def admission_method(request, voters):
    """Resolve the integrated proposal after the final historical identity screen."""
    requested = method(request)
    if voters is None:
        return requested
    if (request.mode != JOINT or request.coverage != "established" or type(voters) is not int
            or not 0 <= voters <= len(set(request.smiles))):
        raise ValueError("Invalid approved chemical voter count.")
    return "independent" if voters == 1 else _joint_method(voters)


def _ten(seq):
    return (type(seq) is list and len(seq) == 10
            and all(isinstance(s, str) and ACCESSION.fullmatch(s) for s in seq)
            and len(set(seq)) == 10)


def _check_order(parent, issued, keep):
    if not (_ten(parent) and _ten(issued) and sorted(parent) == sorted(issued)
            and parent[:keep] == issued[:keep]):
        raise ValueError("Historical order changed membership or a protected rank.")


def historical_result(request, packet, *, voters=None):
    choice = admission_method(request, voters)
    if (choice not in H_PROFILES
            or set(packet) != {"schema", "method", "request_sha256", "proof_sha256", "results"}
            or packet["schema"] != "aigis-h-provider-v1" or packet["method"] != choice
            or packet["request_sha256"] != request.raw_sha256
            or not SHA.fullmatch(packet["proof_sha256"])
            or type(packet["results"]) is not list):
        raise ValueError("Historical receipt does not match the submitted request.")
    route, keep = H_PROFILES[choice]
    status, rows, accepted, decisions = [], [], [], []
    for position, (key, row) in enumerate(zip(request.ids, packet["results"], strict=True)):
        if (set(row) != {"query_id", "status", "parent", "targets"} or row["query_id"] != key
                or row["status"] not in STATUSES):
            raise ValueError("Invalid historical release decision.")
        issued = row["status"] == "eligible"
        decisions.append(row["status"])
        status.append(dict(query_id=key, state="issued" if issued else row["status"]))
        if not issued:
            if row["targets"] != [] or row["parent"] != []:
                raise ValueError("Withheld historical rows cannot contain predictions.")
            continue
        parent, final = row["parent"], row["targets"]
        _check_order(parent, final, keep)
        accepted.append(position)
        entries = [
            dict(rank=i + 1, accession=acc, **dict.fromkeys(SCORES),
                 response_margin=None, response_status="not_requested",
                 evidence=dict(parent_rank=parent.index(acc) + 1, protected=i < keep))
            for i, acc in enumerate(final)
        ]
        rows.append(dict(query_id=key, applied=route, identity_alert=False, targets=entries,
                         evidence=dict(protected_prefix=keep, order_changed=parent != final)))
    subset = replace(request, ids=tuple(request.ids[i] for i in accepted),
                     smiles=tuple(request.smiles[i] for i in accepted))
    if voters is not None and (voters > len(accepted) or bool(voters) != bool(accepted)):
        raise ValueError("Chemical voters and accepted rows disagree.")
    return dict(mode=INDEPENDENT if choice == "independent" else request.mode,
                coverage=request.coverage, catalogue=CATALOGUES[request.coverage],
                objective=request.objective, request_sha256=request.raw_sha256,
                canonical_input_sha256=digest(request.tsv()), issued_input_sha256=digest(subset.tsv()),
                delivery="historical_h", architecture="1.0", development=True, response_model=None,
                status=status, results=rows, notice="Learned admission returns ordinal ranks only.",
                provenance=dict(method=choice, proof_sha256=packet["proof_sha256"],
                                **({"approved_voters": voters} if voters is not None else {}),
                                decisions=decisions, labels=False, acquisition="frozen"))


def check_historical(result):
    """Verify archived H output without loading a model or accepting new orders."""
    p = result["provenance"]
    kind = p["method"]
    if (kind not in H_PROFILES or p.get("labels") is not False
            or p.get("acquisition") != "frozen" or not SHA.fullmatch(p["proof_sha256"])
            or result["coverage"] != "established" or result["objective"] != "balanced"
            or result["mode"] != (INDEPENDENT if kind == "independent" else JOINT)
            or result["response"] is not False or result["submitted"] > 160
            or not SHA.fullmatch(result["issued_input_sha256"])):
        raise ValueError("Unsupported historical profile or provenance.")
    route, keep = H_PROFILES[kind]
    for decision, entry in zip(p["decisions"], result["status"], strict=True):
        if decision not in STATUSES or entry["state"] != ("issued" if decision == "eligible" else decision):
            raise ValueError("Historical eligibility changed.")
    for row in result["results"]:
        targets = row["targets"]
        original = [v["evidence"]["parent_rank"] for v in targets]
        if (row["applied"] != route or sorted(original) != list(range(1, 11))
                or any(type(rank) is not int for rank in original)
                or row["evidence"]["protected_prefix"] != keep
                or row["evidence"]["order_changed"] is not (original != sorted(original))
                or any(t["evidence"]["protected"] is not (i < keep) for i, t in enumerate(targets))):
            raise ValueError("Inconsistent historical rank trace.")
        order = [v["accession"] for v in targets]
        parent = [v for _, v in sorted(zip(original, order, strict=True))]
        _check_order(parent, order, keep)


@dataclass(frozen=True)
class Provider:
    driver: Path
    sha256: str
    routes: tuple[str, ...]

    @classmethod
    def read(cls, config: Path):
        obj = checked_json(config.read_bytes())
        if (set(obj) != {"driver", "sha256", "routes"} or type(obj["routes"]) is not list
                or not obj["routes"] or not set(obj["routes"]) <= {"historical", "reviewed"}):
            raise ValueError("Invalid private provider configuration.")
        p = cls(Path(obj["driver"]), obj["sha256"], tuple(obj["routes"]))
        p.check()
        return p

    def check(self):
        if (not self.driver.is_absolute() or self.driver.suffix != ".py" or self.driver.is_symlink()
                or not SHA.fullmatch(self.sha256) or file_sha(self.driver) != self.sha256):
            raise ValueError("Untrusted private driver. Check the installation.")

    def accepts(self, request):
        if ("reviewed" if method(request) == "reviewed" else "historical") not in self.routes:
            raise ValueError("This profile is unavailable on the private provider.")

    def predict(self, source: Path, output: Path):
        if output.exists() or output.is_symlink():
            raise FileExistsError("Choose a new destination.")
        check_sources()
        self.check()
        payload, req = read_request(source)
        self.accepts(req)
        env = {k: v for k, v in os.environ.items() if k != "AIGIS_STAGING_TOKEN"}
        with tempfile.TemporaryDirectory(prefix="aigis-provider-") as folder:
            folder = Path(folder)
            input_path, reply = folder / "request.json", folder / "reply.json"
            write_new(input_path, encode(payload))
            # Operator drivers verify the original provider seal before exporting.
            process = subprocess.run(
                [sys.executable, "-I", "-B", str(self.driver), method(req), str(input_path), str(reply)],
                cwd=folder, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, timeout=12 * 3600,
            )
            if process.returncode != 0 or not reply.is_file() or reply.is_symlink() or reply.stat().st_size > 32 << 20:
                raise RuntimeError("Private worker did not issue a verified result. Check the operator log.")
            packet = checked_json(reply.read_bytes())
            if req.coverage == "reviewed":
                if (packet["release"] != __version__ or packet["coverage"] != "reviewed"
                        or packet["request_sha256"] != req.raw_sha256):
                    raise ValueError("Reviewed response belongs to a different request or release.")
                _validate(packet, _profile(req))
                result = packet
            else:
                result = historical_result(req, packet)
            deliver(result, req, output)
        return verify(output, req)
