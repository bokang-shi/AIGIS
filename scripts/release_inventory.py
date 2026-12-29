"""Regenerate the distribution and private asset indexes from the pinned research code.

Run from the tagged checkout. No asset, model, query or result file is read.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "research/phase20"
DEST = ROOT / "src/aigis/release"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def constants(name):
    module = ast.parse((HERE / name).read_bytes())
    values = {}
    for item in module.body:
        if isinstance(item, ast.Assign) and isinstance(item.targets[0], ast.Name):
            try:
                values[item.targets[0].id] = ast.literal_eval(item.value)
            except ValueError:
                pass
    return values


def engine():
    joint = HERE / "joint"
    native = HERE / "native"
    members = {HERE / name for name in (
        "__init__.py", "__main__.py", "backends.py", "interface.py", "runtime.py",
        "priority.py", "extensions.py", "reviewed.py", "direct.py", "candidate.py",
        "selectivity.py", "selective_kernel.py", "closest20.cpp", "molecules.py",
        "response/__init__.py", "response/model.py", "response/weights.json",
        "joint/check.py", "joint/combined_calibrations20.py", "joint/manifest.json",
        "joint/paired_manifest.json", "joint/relay_runtime_manifest.json",
        "joint/residual_manifest.json", "native/evidence/kernel_service.json",
        "native/evidence/error_service.json",
    )}
    members.update(ROOT / "research/phase19/response" / name for name in
                   ("model.py", "__init__.py", "chemistry.py", "weights.json"))
    members.add(joint / read(joint / "paired_manifest.json")["service"])
    for name in ("manifest", "residual_manifest", "relay_runtime_manifest"):
        members.update(joint / key for key in read(joint / (name + ".json"))["sources"])
    for key in ("kernel", "error"):
        members.update(native / name for name in
                       read(native / f"evidence/{key}_service.json")["source_lf"])
    # Optional historical reconstruction H. The original runtime reconstructs the
    # signed LF byte streams, including the earlier projection corrections.
    members.update(ROOT / "research" / name for name in read(native / "distribution.json"))
    for label in ("distribution", "population", "acquisition", "isolated", "tiled", "resident"):
        spec = native / (label + ".json")
        members.add(spec)
        members.update(native / name for name in read(spec).get("native", {}))
    files = {p.relative_to(ROOT).as_posix(): sha(p) for p in members}
    for name, pin in read(joint / "manifest.json")["imported_lf"].items():
        if sha(ROOT / "src" / name) != pin:
            raise ValueError(f"Changed chemistry implementation {name}")
        files[name] = pin
    return {"schema": "aigis-engine-v1", "files": files}


def installation():
    active = constants("direct.py")
    common = read(HERE / "joint/manifest.json")["private_bindings"]
    common.update({
        "XVIII/models/fixed/series/original/service/service.json": active["GUARD"],
        "XVIII/models/fixed/series/original/service/historical.npz": active["HISTORY"],
        "XX/workstation/integration/established-ac43e52d0b7d3bb5.tsv": active["AXIS"],
    })
    alternatives = {}
    for key, mode in (("kernel", "kernel"), ("error", "average")):
        spec = read(HERE / f"native/evidence/{key}_service.json")
        locations = {role: f"XX/{spec['locations_relative_to']}/{folder}"
                     for role, folder in spec["locations"].items()}
        files = {f"{locations[role]}/{name}": value
                 for role, section in spec["weights"].items() for name, value in section.items()}
        alternatives[mode] = {"model": spec["signature"], "files": files, "locations": locations}

    backend, worker = constants("backends.py"), constants("reviewed.py")
    bindings = backend["REVIEWED_BUNDLES"]
    stack = f"XVIII/releases/{worker['RELEASE']}"
    reviewed = {
        f"{stack}/SHA256SUMS": worker["CHECKS"],
        f"{stack}/community/predict18.py": worker["PROGRAM"],
        "XVIII/publication/bundles/ensemble-7fbe04baa7d21cda/manifest.json": bindings["parent"],
        "XVIII/publication/bundles/ensemble-7fbe04baa7d21cda/run.py":
            "b3cb63d006d86a22877f466d055e95b54f809a6a8dab727ed642f502cad86da2",
        "XVIII/publication/bundles/research-1d73cd26a1749196/manifest.json":
            "1d73cd26a17491961882a91179fb622ac60c8e43cf0094f14be78f75ddd471da",
        "XVIII/publication/bundles/series-514e2d250c12f783/manifest.json":
            "514e2d250c12f7837ac2ae56de222ee4e7197926850831ea526d97b35b8652b6",
        "XVIII/publication/bundles/library-2854b6ff99e84e7c/manifest.json":
            "67725099771321fa94a8cd191f5c89296445dbb9fd02b14b0b40c42ce5107f78",
        "XVIII/publication/bundles/library-2854b6ff99e84e7c/code/evaluation/joint_broad_identity18.py":
            "d7de898edb0b8113c91f0cdd5b5182314945f09afa372dcd7056d2a5482a9690",
        "XVIII/workstation/renewal/pack.json": bindings["update"],
        "XVIII/workstation/residual/course.json": bindings["response"],
        "XVIII/workstation/community/consensus_stable.json": backend["PEER_GRAPH"],
    }
    locations = {"original_weights": "XIX/workstation/models/approved01",
                 "graded_weights": "XX/workstation/packets/response_b/workstation/response/models",
                 "axis": "XX/workstation/integration/axis.json"}
    weights = read(HERE / "response/weights.json")
    response = {locations["axis"]: weights["accession_sha256"]}
    for family, members in weights["members"].items():
        parent = locations["original_weights" if family == "moleculeV" else "graded_weights"]
        response.update({f"{parent}/{row['file']}": row["sha256"] for row in members})
    return {
        "schema": "aigis-assets-v1",
        "established": {"files": common},
        "reviewed": {"files": reviewed},
        "response": {"files": response, "locations": locations, "proteins": weights["proteins"]},
        **alternatives,
    }


def historical():
    spec = read(HERE / "native/acquisition.json")
    cfg = constants("native/contract20.py")
    cpu = constants("../phase19/independent/raw_finish19.py")
    bases = {
        "AIGIS_NATIVE_PRIOR": "XX/inputs/native/acquireA",
        "AIGIS_NATIVE_REFERENCE": "XX/results/native/nAcquireGP/66d65f2e7fa53b25/344084.pbs-8",
    }
    files = {
        "WORK/phase17/input/graph_cache/manifest.json": cfg["META"],
        "LAST/incumbent/challenge/checks.json": cpu["OFFICIAL"],
        "LAST/receipts/live.json": cpu["LIVE"],
        "wheel/aigis/phase15/configs/inference.json": cfg["FILE"],
        "wheel/aigis/phase17/stacked.py": cfg["ORDER"],
    }
    for name, record in spec["AIGIS_NATIVE_PRIOR"]["files"].items():
        files[bases["AIGIS_NATIVE_PRIOR"] + "/" + name] = record["sha256"]
    for name, pin in spec["AIGIS_NATIVE_REFERENCE"]["sha256"].items():
        files[bases["AIGIS_NATIVE_REFERENCE"] + "/" + name] = pin
    return dict(schema="aigis-historical-h-v1", locations=bases, files=files,
                mode="frozen", population="expert448",
                encoder=dict(assets="WORK/resources", entries=870, bytes=10187570480,
                             graph_cache="WORK/phase17/input/graph_cache", graph_bytes=6089072768,
                             nomination_python="WORK/nomination/bin/python", native="WORK/native",
                             stamp=cfg["PRIOR_STAMP"]),
                private_releases=["XIX/releases/" + cpu["SOURCE"], "XIX/releases/f8fa4b5adfd2444c"],
                runtime_manifests={name: sha(HERE / "native" / (name + ".json")) for name in
                                   ("distribution", "population", "acquisition", "isolated", "tiled", "resident")})


def examples():
    return {name: read(ROOT / "examples/research" / (name + ".json"))
            for name in ("single", "library", "reviewed", "selective-response")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Rebuild the checked-in indexes")
    write = parser.parse_args().write
    for name, data in [("engine", engine()), ("assets", installation()), ("historical_assets", historical()), ("examples", examples())]:
        path = DEST / f"{name}.json"
        contents = (json.dumps(data, indent=2, sort_keys=True) + "\n").encode()
        if write:
            path.write_bytes(contents)
        if path.read_bytes() != contents:
            raise SystemExit(f"Changed {path.name}. Audit the difference before updating.")
        print(path.name, sha(path))


if __name__ == "__main__":
    main()
