"""Assemble frozen project inputs into an external AIGIS reference, without recuration."""
import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import pickle
import shutil
import sqlite3
import numpy as np
from rdkit import rdBase
from .index import ProteinIndex, ProteinRecord
from .reference import create_identity_schema, index_identity_schema, reference_neutral_key, sha256, ReferenceData
from ..config import load_configuration

def rows(path):
    path = Path(path)
    with (gzip.open(path, "rt", encoding="utf-8", newline="") if path.suffix == ".gz" else path.open(encoding="utf-8-sig", newline="")) as handle:
        yield from csv.DictReader(handle, delimiter="\t")

def build_reference(workspace, phase2c_data, phase2_data, biology_data, output,
                    *, host="localhost", port=5432, user="postgres", database="chembl_34"):
    """Inputs are trusted local research artifacts. Passwords use libpq environment/pgpass."""
    workspace, phase2c_data, phase2_data, biology_data, output = map(Path, (workspace, phase2c_data, phase2_data, biology_data, output))
    source_meta = json.loads((phase2c_data / "inputs/complete.json").read_text())
    if source_meta["software"]["rdkit"] != rdBase.rdkitVersion:
        raise ValueError("Source and current RDKit versions differ")
    if output.exists():
        raise FileExistsError("Output already exists; use the existing bundle or a new directory")
    target_rows = list(rows(workspace / "biological_augmentation/target_protein_index.tsv"))
    target_indices = np.array([int(r["protein_index"]) for r in target_rows])
    np.testing.assert_array_equal(target_indices, np.load(phase2c_data / "predictions/protein_indices.npy"))
    annotations = json.loads((phase2_data / "inputs/annotations.json").read_text())
    mapping = {int(r["protein_index"]): r for r in annotations["target_mapping"].values()}
    proteins = [ProteinRecord(i, int(r["protein_index"]), mapping[int(r["protein_index"])]["chembl_target_id"],
        r["uniprot_accession"], mapping[int(r["protein_index"])]["gene_symbol"]) for i, r in enumerate(target_rows)]
    global_rows = sorted(rows(biology_data / "processed/protein_index.tsv.gz"), key=lambda r: int(r["protein_index"]))
    global_order = [[int(r["protein_index"]), r["uniprot_accession"]] for r in global_rows]
    if [r[0] for r in global_order] != list(range(len(global_order))):
        raise ValueError("Original global protein ordering is not contiguous")
    global_digest = hashlib.sha256(json.dumps(global_order, separators=(",", ":")).encode()).hexdigest()
    index = ProteinIndex(proteins, len(global_rows), global_digest)
    if len(proteins) != 2637:
        raise ValueError("Frozen target universe must contain exactly 2637 proteins")
    reference_file = phase2c_data / "inputs/reference.pkl"
    if sha256(reference_file) != source_meta["reference_pickle_sha256"]:
        raise ValueError("Source reference checksum mismatch")
    with reference_file.open("rb") as handle:
        reference = pickle.load(handle)
    if len(reference) != source_meta["reference_molecules"]:
        raise ValueError("Source reference count mismatch")
    output.parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    staging = output.with_name(output.name + ".building-" + stamp)
    staging.mkdir()
    (staging / "protein_index.json").write_text(json.dumps([asdict(r) for r in proteins], indent=2) + "\n", encoding="utf-8")
    target_to_column = {r.chembl_target_id: r.vector_index for r in proteins}
    sqlite = sqlite3.connect(staging / "reference.sqlite")
    create_identity_schema(sqlite)
    try:
        for lo in range(0, len(reference), 2000):
            batch = []
            for offset, (ligand_id, smiles, targets) in enumerate(reference[lo:lo+2000]):
                cols = [target_to_column["CHEMBL" + t] for t in targets if "CHEMBL" + t in target_to_column]
                batch.append((lo + offset, "CHEMBL" + ligand_id, smiles, ",".join(map(str, cols)), reference_neutral_key(smiles)))
            sqlite.executemany("INSERT INTO reference VALUES(?,?,?,?,?)", batch)
            if lo % 100000 == 0:
                print(f"Reference identity preparation: {lo}/{len(reference)}", flush=True)
        metadata = json.loads((phase2_data / "inputs/equivalent_molecules.json").read_text())
        sqlite.executemany("INSERT INTO known_queries VALUES(?,?,?,?)", [
            (r["chembl_id"], r["canonical_smiles"], str(r["parent_molregno"]), r["standard_inchi_key"].split("-")[0])
            for r in metadata["query_rows"]])
        import psycopg2
        connection = psycopg2.connect(host=host, port=port, user=user, dbname=database, connect_timeout=20)
        connection.set_session(readonly=True)
        identity_count = 0
        try:
            with connection.cursor() as cursor:
                cursor.execute("SHOW transaction_read_only")
                if cursor.fetchone()[0] != "on":
                    raise ValueError("Source database session is not read-only")
                cursor.execute("SELECT name FROM version WHERE name='ChEMBL_34'")
                if not cursor.fetchone():
                    raise ValueError("The source database is not ChEMBL34")
            with connection.cursor(name="aigis_identity_export") as cursor:
                cursor.itersize = 10000
                cursor.execute("""SELECT m.chembl_id,coalesce(h.parent_molregno,m.molregno),s.standard_inchi_key
                    FROM molecule_dictionary m LEFT JOIN compound_structures s USING(molregno)
                    LEFT JOIN molecule_hierarchy h USING(molregno) ORDER BY m.molregno""")
                while True:
                    values = cursor.fetchmany(10000)
                    if not values:
                        break
                    sqlite.executemany("INSERT INTO molecules VALUES(?,?,?)", [
                        (lid, str(parent), key.split("-")[0] if key else None) for lid, parent, key in values])
                    identity_count += len(values)
        finally:
            connection.close()
        missing = sqlite.execute("SELECT count(*) FROM reference r LEFT JOIN molecules m ON r.ligand_id=m.ligand_id WHERE m.ligand_id IS NULL").fetchone()[0]
        if missing:
            raise ValueError("Reference ligands are missing from the ChEMBL identity catalogue")
        index_identity_schema(sqlite)
        sqlite.commit()
        sqlite.execute("PRAGMA optimize")
    finally:
        sqlite.close()
    fingerprint_files = {}
    for name, filename, width in [("aigis_default", "morgan_r3.bin", 256), ("maccs_anchor", "maccs.bin", 21),
                                  ("moltarpred_refined", "morgan_r2.bin", 256)]:
        config = load_configuration(name)
        src = phase2c_data / "fingerprints" / filename
        if src.stat().st_size != len(reference) * width:
            raise ValueError("Source fingerprint cache shape mismatch")
        shutil.copyfile(src, staging / filename)
        fingerprint_files[config.fingerprint_key] = {"file": filename, "bytes_per_fingerprint": width,
                                                    "specification": config.fingerprint_spec}
    manifest = {"schema_version": 1, "profile": "chembl34_phase2c_human", "rdkit_version": rdBase.rdkitVersion,
        "reference_count": len(reference), "identity_catalogue_molecules": identity_count,
        "protein_index": {"sha256": index.sha256, "global_size": index.global_size,
                          "global_order_sha256": global_digest, "version": "chembl34_uniprot2026_04_phase2c"},
        "fingerprints": fingerprint_files,
        "source_checksums": {"phase2c_reference": sha256(reference_file),
            "phase2c_config": sha256(workspace / "chemical_refinement/phase2c_2026-12-04/config.json"),
            "original_target_index": sha256(workspace / "biological_augmentation/target_protein_index.tsv"),
            "original_global_index": sha256(biology_data / "processed/protein_index.tsv.gz"),
            "frozen_reference_keep_mask": sha256(phase2_data / "inputs/reference_keep_positions.npy")},
        "exclusion_policy": "Frozen Phase II 100-query base mask plus per-query ChEMBL ID/parent-family, stored InChI connectivity, exact SMILES and conditional neutral-fragment reference identity rules; no fingerprint standardization",
        "files": {p.name: sha256(p) for p in sorted(staging.iterdir()) if p.is_file()}}
    (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    staging.rename(output)
    print(f"Reference bundle created: {len(reference)} ligands, {len(proteins)} proteins", flush=True)
    return manifest

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ["workspace", "phase2c-data", "phase2-data", "biology-data", "output"]:
        parser.add_argument("--" + option, required=True)
    parser.add_argument("--pg-host", default="localhost")
    parser.add_argument("--pg-port", type=int, default=5432)
    parser.add_argument("--pg-user", default="postgres")
    parser.add_argument("--pg-database", default="chembl_34")
    args = parser.parse_args(argv)
    build_reference(args.workspace, args.phase2c_data, args.phase2_data, args.biology_data, args.output,
                    host=args.pg_host, port=args.pg_port, user=args.pg_user, database=args.pg_database)

if __name__ == "__main__":
    main()
