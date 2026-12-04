"""Tiny synthetic references, not ChEMBL data or benchmark annotations."""
from dataclasses import asdict
import hashlib
import json
import sqlite3
from pathlib import Path
from rdkit import Chem, rdBase
from aigis.data.index import ProteinIndex, ProteinRecord
from aigis.data.reference import create_identity_schema, index_identity_schema, reference_neutral_key, sha256

def make_reference(directory, ligands=None, parent_ids=None):
    directory = Path(directory)
    directory.mkdir(parents=True)
    if ligands is None:
        ligands = [("CCO", (0, 1)), ("CCN", (0,)), ("CCC", (1,)), ("CNC", (2,))]
    records = [ProteinRecord(0, 2, "CHEMBL9000000003", "SYNTH_PROTEIN_A", "SYNTH_A"),
               ProteinRecord(1, 8, "CHEMBL9000000001", "SYNTH_PROTEIN_B", "SYNTH_B"),
               ProteinRecord(2, 12, "CHEMBL9000000002", "SYNTH_PROTEIN_C", "SYNTH_C")]
    global_digest = hashlib.sha256(b"synthetic-global-order").hexdigest()
    index = ProteinIndex(records, 20, global_digest)
    (directory / "protein_index.json").write_text(json.dumps([asdict(r) for r in records]))
    conn = sqlite3.connect(directory / "reference.sqlite")
    create_identity_schema(conn)
    for i, (smiles, proteins) in enumerate(ligands):
        ligand_id = "CHEMBL9" + str(i + 1).zfill(9)
        conn.execute("INSERT INTO reference VALUES(?,?,?,?,?)", (i, ligand_id, smiles, ",".join(map(str, proteins)), reference_neutral_key(smiles)))
        parent = str(i + 1) if parent_ids is None else parent_ids[i]
        key = Chem.MolToInchiKey(Chem.MolFromSmiles(smiles)).split("-")[0]
        conn.execute("INSERT INTO molecules VALUES(?,?,?)", (ligand_id, parent, key))
    index_identity_schema(conn)
    conn.commit()
    conn.close()
    manifest = {"schema_version": 1, "profile": "synthetic_test_only", "rdkit_version": rdBase.rdkitVersion,
        "reference_count": len(ligands), "protein_index": {"sha256": index.sha256, "global_size": 20,
        "global_order_sha256": global_digest}, "fingerprints": {}, "files": {
        p.name: sha256(p) for p in directory.iterdir() if p.is_file()}}
    (directory / "manifest.json").write_text(json.dumps(manifest))
    return directory
