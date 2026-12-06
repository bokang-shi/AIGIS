"""Add a pinned fingerprint cache without duplicating or modifying reference data."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import numpy as np
from rdkit import rdBase
from ..config import load_configuration
from ..chemistry.fingerprints import parse_smiles, generate_fingerprint, binary_fingerprint
from .reference import ReferenceData, sha256

def extend_reference(base_reference, output, configuration="moltarpred_refined", *, source_cache=None, source_sha256=None):
    base_reference, output = Path(base_reference).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError("Output exists; do not overwrite a validated reference")
    if source_cache is None and source_sha256 is not None:
        raise ValueError("source_sha256 requires source_cache")
    config = load_configuration(configuration)
    with ReferenceData(base_reference) as base:
        if base.manifest["schema_version"] != 1:
            raise ValueError("Extend the original schema-1 bundle, not an overlay")
        if config.fingerprint_key in base.manifest.get("fingerprints", {}):
            raise ValueError("The requested fingerprint already exists in the base")
        width = (config.fingerprint_bits + 7) // 8
        if source_cache is not None:
            source_cache = Path(source_cache)
            if not source_sha256 or sha256(source_cache) != source_sha256:
                raise ValueError("A copied cache requires its trusted expected full SHA-256")
            if source_cache.stat().st_size != len(base.ligands) * width:
                raise ValueError("Source fingerprint cache size/order mismatch")
            # Its full hash pins the archived cache; fresh samples verify linkage to this ordered reference.
            size = min(512, len(base.ligands))
            sample = np.sort(np.random.default_rng(34001).choice(len(base.ligands), size=size, replace=False))
            with source_cache.open("rb") as handle:
                for pos in sample:
                    handle.seek(int(pos) * width)
                    expected = binary_fingerprint(generate_fingerprint(parse_smiles(base.ligands[int(pos)].smiles), config))
                    if handle.read(width) != expected:
                        raise ValueError("Source cache does not match the requested ordered fingerprints")
        output.parent.mkdir(parents=True, exist_ok=True)
        staging = output.with_name(output.name + ".building-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
        staging.mkdir()
        filename = "fingerprint_" + config.fingerprint_key + ".bin"
        if source_cache is not None:
            shutil.copyfile(source_cache, staging / filename)
        else:
            with (staging / filename).open("wb") as handle:
                for ligand in base.ligands:
                    handle.write(binary_fingerprint(generate_fingerprint(parse_smiles(ligand.smiles), config)))
        manifest = {"schema_version": 2, "profile": base.manifest["profile"], "rdkit_version": rdBase.rdkitVersion,
            "reference_count": len(base.ligands), "protein_index": base.manifest["protein_index"],
            "base_reference": {"path": Path(os.path.relpath(base_reference, output)).as_posix(), "manifest_sha256": sha256(base_reference / "manifest.json")},
            "fingerprints": {config.fingerprint_key: {"file": filename, "bytes_per_fingerprint": width, "specification": config.fingerprint_spec}},
            "fingerprint_provenance": {"method": "pinned archived cache with fresh deterministic samples" if source_cache else "fresh generation from immutable ordered base",
                "source_sha256": source_sha256, "sample_seed": 34001 if source_cache else None,
                "fresh_sample_count": min(512, len(base.ligands)) if source_cache else None},
            "files": {filename: sha256(staging / filename)}}
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        staging.rename(output)
    return manifest

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-reference", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--configuration", default="moltarpred_refined", help="Preset or JSON path defining the requested fingerprint")
    parser.add_argument("--source-cache", help="Optional trusted archived fingerprint byte file")
    parser.add_argument("--source-sha256", help="Required full expected SHA-256 when copying a cache")
    args = parser.parse_args(argv)
    extend_reference(args.base_reference, args.output, args.configuration,
                     source_cache=args.source_cache, source_sha256=args.source_sha256)
    print("Fingerprint overlay created; original reference data unchanged")

if __name__ == "__main__":
    main()
