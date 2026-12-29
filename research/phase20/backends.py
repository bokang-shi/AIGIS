"""Private backend adapters. Submit one request to one isolated, trusted process."""
from __future__ import annotations

import importlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import uuid

from .interface import Request, JOINT, checked_json, digest, write_new
from . import reviewed, extensions, priority
from .runtime import (ACQUISITION_ENGINES, ACQUISITION_MANIFEST, ISOLATED, ISOLATED_MANIFEST,
                      TILED, TILED_MANIFEST, RESIDENT, RESIDENT_MANIFEST, POPULATION_ENGINES,
                      POPULATION_MANIFEST, acquisition, population)


REVIEWED_BUNDLES = {
    "parent": "7fbe04baa7d21cda6d777bb1aac958106d0761c2ea60fb30a82209e81e9826e2",
    "update": "cd37f1473a43afb06c1acbc8e0e0a0d8208657df67ab26e866760259441c0f1e",
    "response": "ada1bb04152caceb3d8b340fdd0eba1c3bdf4ba29f3c5769e83a44de27a9dd32",
}
PEER_GRAPH = "1a301bb530f50a0223eb137d44752e233d4fb3cc696be62d63b38da549f6379c"
MOLECULAR = "6fd18b4f4c1b509e60255a4c85305f162a29ca78337d3698c0fadea8a558ae85"
CPU = "0806494f924b41324cfb4426ed2c53dc614b9b75b73583c0e3517dfd1a286e8f"
CONTRACT = "fdc480cbdfe7b2737cdaa0b7d2564f5b4749e8309678abf96696c81f422a5d12"
SINGLETON = "8458432470bfefdbd2cb223f206143856b8eb1c0ad2daa99f3b94e1d9b3abd92"
STRICT_WORKER = "0c9344d366d321925f2ab5a47631fd1e8f863db370ca73d48201867574fbf4c2"
INDEPENDENT_POLICY = {"balanced": "registered_dominance_admitted", "recovery": "registered_dominance"}


def reviewed_rows(req: Request, packet: dict) -> tuple[list[dict], dict]:
    required = dict(mode=req.mode, strategy=req.route, rows=req.size, catalogue=20429, through=2024,
                    development=True, architecture="1.0", input_sha256=digest(req.tsv()),
                    graph=PEER_GRAPH if req.mode == JOINT else None,
                    source=reviewed.PROGRAM, release=reviewed.RELEASE, **REVIEWED_BUNDLES)
    if req.coverage != "reviewed" or any(k not in packet or packet[k] != v for k, v in required.items()):
        raise ValueError("The reviewed output failed validation.")
    output = []
    for key, raw in zip(req.ids, packet["results"], strict=True):
        applied = raw["applied"]
        if key != raw["query_id"] or applied not in {req.route, "historical", "recovery", "updated_challenger"}:
            raise ValueError("Invalid reviewed row or strategy.")
        if raw["order"] != [x["uniprot"] for x in raw["ranked"]]:
            raise ValueError("Protein annotations disagree with the order.")
        if req.route == "tail" and applied == "tail" and raw["order"][:5] != raw["independent_order"][:5]:
            raise ValueError("Joint prefix protection failed.")
        if applied == "recovery" and req.mode != JOINT and req.route != "recovery":
            raise ValueError("Unexpected objective fallback.")
        if any(type(raw[k]) is not bool for k in ("eligible", "response_eligible", "peer_eligible")):
            raise ValueError("Invalid eligibility flags.")
        targets = []
        for entry in raw["ranked"]:
            if type(entry["reviewed_index"]) is not int or not 0 <= entry["reviewed_index"] < 20429:
                raise ValueError("Invalid reviewed position.")
            evidence = {k: entry[k] for k in (
                "direct_historical_support", "registered_in_2024", "outside_independent_pool",
                "peer_votes_for_gated_pick", "independent_position", "anchor_rank"
            ) if k in entry}
            targets.append(dict(rank=entry["rank"], accession=entry["uniprot"], evidence=evidence))
        output.append(dict(query_id=key, identity_alert=not raw["response_eligible"],
                           applied=applied, targets=targets,
                           evidence={"peer_eligible": raw["peer_eligible"],
                                     "refresh_eligible": raw["refresh_eligible"],
                                     "qualifying_peers": raw.get("qualifying_peers")}))
    return output, dict(build=reviewed.RELEASE, through=2024, program=reviewed.PROGRAM,
                        inventory=reviewed.CHECKS, graph=required["graph"])


def run_reviewed(req: Request, threads: int):
    if req.coverage != "reviewed":
        raise ValueError("Wrong target axis.")
    with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]) as location:
        source = Path(location) / "inputs.tsv"
        write_new(source, req.tsv())
        packet, _ = reviewed.run(source, req.route, uuid.uuid4().hex, threads=threads)
    return reviewed_rows(req, packet)


def check_release(path: Path, expected: str):
    if reviewed.sha(path) != expected:
        raise ValueError("Unrecognised installed component.")


PROJECTED = "65fa6670d84067c64ebc62472b62b37d442cc341c00399a4ae1a8c4dc143876b"
PROJECTED_SUPPORT = "8287f043529b85d4adabe8301c92f961da391983f1032f894eedc5886fe01d14"
PROJECTED_TILES = "f070b747f59dc21b2ebcf8b9c0b76ae873992a80fa848a499e30ad583312648d"


def encoder(engine: str) -> tuple[str, str, list[str]]:
    if engine == "batch":
        return "canonical20.py", MOLECULAR, []
    if engine in ("singleton", "projected"):
        return "resolved20.py", SINGLETON, ["1"]
    if engine in POPULATION_ENGINES:
        name = "population_encode20.py"
        return name, population()["native"][name]["sha256"], ["1"]
    raise ValueError("Unknown molecular encoder.")


def encode_established(req: Request, config: Path, output: Path, *, runtime: Path,
                       engine: str = "batch") -> str:
    if req.coverage != "established":
        raise ValueError("Wrong target axis.")
    script, signature, width = encoder(engine)
    check_release(runtime / script, signature)
    check_release(runtime / "contract20.py", CONTRACT)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        raw = Path(temp) / "queries.smi"
        write_new(raw, req.molecules())
        subprocess.run([sys.executable, "-B", str(runtime / script), "--config", str(config),
                        "--request", str(raw), str(output), *width, "--launch"], check=True)
    return reviewed.sha(output / "receipt.json")


def validate_bridge(req: Request, folder: Path, receipt_sha256: str):
    if req.coverage != "established":
        raise ValueError("Wrong target axis.")
    check_release(folder / "receipt.json", receipt_sha256)
    proof = checked_json((folder / "receipt.json").read_bytes())
    key = proof["key"]
    info = key["resources"]
    if (proof["molecules"] != req.size or key["source"] != digest(req.molecules()) or key["held_role"] is not None or key["paired"]
            or set(proof["roles"]) != {"frozen"} or info["algorithm"] != "canonical-160-high-v1"
            or info["source"]["canonical20"] != MOLECULAR or info["source"]["contract20"] != CONTRACT
            or info["branch_width"] != 160 or info["policy"] != "high"):
        raise ValueError("Only a fresh unpaired frozen molecular call is accepted.")
    role = proof["roles"]["frozen"]
    prefix = folder / "frozen"
    check_release(prefix / "request.json", role["request"])
    check_release(prefix / "input.npz", role["payload"])
    request = checked_json((prefix / "request.json").read_bytes())
    if (role["count"] != req.size or request["mode"] != "frozen" or request["fold"] is not None
            or request["packet"]["file"] != role["payload"] or request["count"] != req.size):
        raise ValueError("Molecular role or input integrity mismatch.")
    return prefix


def established_rows(req: Request, rows: list[dict], policy: str) -> list[dict]:
    if req.coverage != "established":
        raise ValueError("Wrong target axis.")
    result = []
    for key, row in zip(req.ids, rows, strict=True):
        targets = []
        for t in row["targets"]:
            if type(t["protein_index"]) is not int or not 0 <= t["protein_index"] < 2637:
                raise ValueError("Invalid legacy position.")
            # The legacy conditional value is not the separate mixed-endpoint response model.
            targets.append(dict(rank=t["rank"], accession=t["accession"],
                                evidence={"native_nomination": t["conditional_margin"] is not None}))
        result.append(dict(query_id=key, targets=targets, identity_alert=row["identity_alert"],
                           applied=policy, evidence={"eligible_catalogue": 2117}))
    return result


def run_established(req: Request, folder: Path, receipt_sha256: str, threads: int,
                    *, runtime: Path, engine: str = "batch", ranking: str = "registered",
                    lead_priority: bool = False, library_stability: bool = False):
    return established_profiles([req], folder, receipt_sha256, threads, runtime=runtime,
                                engine=engine, rankings=[ranking], lead_priority=lead_priority,
                                library_stability=library_stability)[0]


def established_profiles(requests: list[Request], folder: Path, receipt_sha256: str,
                         threads: int, *, runtime: Path, engine: str = "batch",
                         rankings: list[str] | None = None, lead_priority: bool = False,
                         library_stability: bool = False):
    """For a private comparison, compute the molecular and ranking passes just once."""
    if not requests:
        raise ValueError("Missing request.")
    if not os.getenv("PBS_JOBID") or not 1 <= threads <= min(24, int(os.getenv("THREADS", "1"))):
        raise RuntimeError("Use a scheduled CPU worker within its allocation.")
    req = requests[0]
    if rankings is None:
        rankings = ["registered"] * len(requests)
    for item, rule in zip(requests, rankings, strict=True):
        extensions.allowed(item, rule)
        if lead_priority and item.route == "recovery":
            priority.available(item)
    if library_stability and "adaptive" not in rankings:
        raise ValueError("Library stability requires the adaptive Joint Prediction build.")
    if lead_priority and not any(r.route == "recovery" for r in requests):
        raise ValueError("No recovery profile for lead priority.")
    if any(other.ids != req.ids or other.smiles != req.smiles or other.coverage != req.coverage
           for other in requests[1:]):
        raise ValueError("Cannot share work across different inputs.")
    if req.coverage != "established":
        raise ValueError("Wrong target axis.")
    _, signature, _ = encoder(engine)
    corrected = engine in POPULATION_ENGINES
    full = engine in ACQUISITION_ENGINES
    projected = full or engine in ("projected", "population-projected")
    singleton = corrected or engine in ("projected", "singleton")
    if corrected:
        release = population()
        for group in ("native", "independent"):
            for name, item in release[group].items():
                check_release(runtime.parent / group / name, item["sha256"])
    elif projected:
        check_release(runtime / "projected_service20.py", PROJECTED)
        check_release(runtime / "panel_support20.py", PROJECTED_SUPPORT)
        check_release(runtime / "panel_tiles20.py", PROJECTED_TILES)
    if singleton:
        if not corrected:
            check_release(runtime / "deterministic20.py", STRICT_WORKER)
        check_release(folder / "receipt.json", receipt_sha256)
        checked_json((folder / "receipt.json").read_bytes())
    else:
        prefix = validate_bridge(req, folder, receipt_sha256)
    check_release(runtime / "serve20.py", CPU)
    check_release(runtime / "contract20.py", CONTRACT)
    more = ()
    if full:
        extension = acquisition(engine)
        for name, item in extension["native"].items():
            check_release(runtime / name, item["sha256"])
        for key in ("AIGIS_NATIVE_REFERENCE", "AIGIS_NATIVE_PRIOR"):
            root = Path(os.getenv(key, ""))
            if not root.is_absolute() or not root.is_dir():
                raise RuntimeError("Install the verified reference and prior before using reconstruction.")
        more = tuple(Path(n).stem for n in extension["native"] if n.endswith(".py"))
    isolated = ("serve20", "contract20", "deterministic20", "panel_support20",
                "panel_tiles20", "projected_service20", "population_service20", "population_projected20")
    if any(m in sys.modules for m in isolated + more):
        raise RuntimeError("Launch a clean isolated worker.")
    sys.path.insert(0, str(runtime))
    module = ("projected_service20" if projected else "deterministic20") if singleton else "serve20"
    if corrected:
        module = release["projected" if projected else "standard"]
    if full:
        module = extension["session"].split(".")[0]
    service = importlib.import_module(module)
    if corrected and (service.POPULATION != "expert448" or service.ALGORITHM != release["algorithm"]):
        raise RuntimeError("Unknown molecular calculation.")
    expected_method = "reconstructed-acquisition-complete" if full else "cpu-scalar-view-support-v1"
    if engine == ISOLATED:
        expected_method = "acquisition-isolated-chemistry"
    if engine == TILED:
        expected_method = "acquisition-isolated-blocks"
    if engine == RESIDENT:
        expected_method = "acquisition-resident-donors"
    if projected and service.CPU_METHOD != expected_method:
        raise RuntimeError("Unexpected CPU projection method.")
    contract = sys.modules["contract20"]
    if any(Path(m.__file__).resolve().parent != runtime.resolve() for m in (service, contract, sys.modules["serve20"])):
        raise RuntimeError("Ambiguous native import.")
    if singleton:
        service.check_encoder()
        inputs = service.bridge(folder, receipt_sha256, req.smiles, digest(req.molecules()))
    else:
        inputs, _ = contract.read_request(prefix)
    if tuple(inputs["input_smiles"].tolist()) != req.smiles:
        raise ValueError("Canonical inputs no longer match the submitted molecules.")
    session = service.Session(dict(mode="frozen", fold=None, threads=threads, local_policy="historical"))
    packet, orders = session.predict(inputs)
    if full:
        imported = [sys.modules[m] for m in more if m in sys.modules]
        if any(Path(m.__file__).resolve().parent != runtime.resolve() for m in imported):
            raise RuntimeError("Ambiguous reconstruction code.")
    results = []
    joint = session.joint(packet, orders) if any(
        r.mode == JOINT and k == "registered" for r, k in zip(requests, rankings, strict=True)
    ) else None
    changes = {key: extensions.alternative(session, packet, orders, threads, key)
               for key in extensions.INDIVIDUAL if key in rankings}
    if "adaptive" in rankings:
        library, vote, sensitivity = extensions.adaptive(session, packet, orders, threads,
                                                         stability=library_stability)
    for item, rule in zip(requests, rankings, strict=True):
        if rule in changes:
            change = changes[rule]
            policy = "agreement_reporting" if rule == "agreement" else "protected_reporting"
            order = change.order
        elif rule == "adaptive":
            policy = "adaptive_" + library.mode
            order = library.order
        elif item.mode == JOINT:
            policy = "previous_prefix"
            order = joint.orders[policy]
        else:
            policy = INDEPENDENT_POLICY[item.route]
            order = orders[policy]
        display = library.display if rule == "adaptive" else session.display(packet, order)
        rows = established_rows(item, display, policy)
        stamp = dict(build=service.ALGORITHM if singleton else "canonical-160-high-v1",
                     program=CPU, encoder=signature, protocol=CONTRACT, packet=receipt_sha256)
        if corrected:
            stamp.update(distribution=POPULATION_MANIFEST, population=service.POPULATION,
                         service=release["native"]["population_service20.py"]["sha256"])
        elif singleton:
            stamp["service"] = STRICT_WORKER
        if projected:
            projected_source = release["native"]["population_projected20.py"]["sha256"] if corrected else PROJECTED
            stamp.update(projected_service=projected_source, cpu_method=service.CPU_METHOD)
        if full:
            stamp.update(acquisition=ACQUISITION_MANIFEST,
                         acquisition_service=extension["native"]["acquisition_live20.py"]["sha256"])
        if engine == RESIDENT:
            stamp.update(resident=RESIDENT_MANIFEST,
                         resident_service=extension["native"]["acquisition_fast20.py"]["sha256"])
        if engine in (TILED, RESIDENT):
            stamp.update(tiling=TILED_MANIFEST,
                         tiling_service=extension["native"]["acquisition_tile20.py"]["sha256"])
        if engine in (ISOLATED, TILED, RESIDENT):
            stamp.update(isolation=ISOLATED_MANIFEST,
                         isolation_service=extension["native"]["acquisition_fields20.py"]["sha256"])
        if rule == "adaptive":
            stamp["ranking"] = vote
            extensions.describe_library(rows, library)
            if library_stability:
                extensions.describe_stability(rows, sensitivity)
        if rule in changes:
            stamp["ranking"] = change.metadata
            extensions.describe_individual(rows, change)
        if lead_priority and item.route == "recovery":
            priority.attach(rows, packet, order, stamp)
        results.append((rows, stamp))
    return results
