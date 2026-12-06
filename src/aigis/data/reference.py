"""Checksummed external reference bundles; no benchmark predictions are loaded."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem.MolStandardize import rdMolStandardize
from .index import ProteinIndex, ProteinRecord
from ..chemistry.fingerprints import generate_fingerprint, parse_smiles, reload_fingerprint, binary_fingerprint

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

@dataclass(frozen=True, slots=True)
class Ligand:
    ligand_id: str
    smiles: str
    protein_columns: tuple

class ReferenceData:
    def __init__(self, directory, *, expected_index_sha256=None):
        self.directory = Path(directory).resolve()
        self.manifest = json.loads((self.directory / "manifest.json").read_text(encoding="utf-8"))
        self._base = None
        if self.manifest.get("schema_version") == 2:
            self._load_overlay(expected_index_sha256)
            return
        if self.manifest.get("schema_version") != 1:
            raise ValueError("Unsupported reference bundle schema")
        if self.manifest["rdkit_version"] != rdBase.rdkitVersion:
            raise ValueError("RDKit version differs from this frozen reference; use the documented environment")
        for relative, expected in self.manifest["files"].items():
            path = (self.directory / relative).resolve()
            if not path.is_relative_to(self.directory) or not path.is_file() or sha256(path) != expected:
                raise ValueError("Reference file/checksum mismatch: " + relative)
        if not {"reference.sqlite", "protein_index.json"}.issubset(self.manifest["files"]):
            raise ValueError("Reference manifest must checksum the database and protein index")
        self._cache_paths = self._validate_caches(self.manifest)
        index = self.manifest["protein_index"]
        rows = json.loads((self.directory / "protein_index.json").read_text(encoding="utf-8"))
        self.protein_index = ProteinIndex([ProteinRecord(**r) for r in rows], index["global_size"],
                                          index["global_order_sha256"], index["sha256"])
        if expected_index_sha256 is not None and self.protein_index.sha256 != expected_index_sha256:
            raise ValueError("Reference does not match the caller's expected protein index")
        database = self.directory / "reference.sqlite"
        self.connection = sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)
        self.ligands = []
        for position, ligand_id, smiles, columns in self.connection.execute(
                "SELECT position,ligand_id,smiles,protein_columns FROM reference ORDER BY position"):
            if position != len(self.ligands):
                raise ValueError("Reference position/order is not contiguous")
            cols = tuple(map(int, columns.split(","))) if columns else ()
            if len(cols) != len(set(cols)) or any(c < 0 or c >= len(rows) for c in cols):
                raise ValueError("Invalid or duplicated ligand-protein association")
            self.ligands.append(Ligand(ligand_id, smiles, cols))
        if len(self.ligands) != self.manifest["reference_count"]:
            raise ValueError("Reference ligand count mismatch")
        self.ligands = tuple(self.ligands)
        self.id_to_position = {r.ligand_id: i for i, r in enumerate(self.ligands)}
        if len(self.id_to_position) != len(self.ligands):
            raise ValueError("Reference ligand IDs are not unique")
        self.associations = tuple(r.protein_columns for r in self.ligands)
        self._fingerprints = {}

    def _validate_caches(self, manifest):
        paths = {}
        for key, cache in manifest.get("fingerprints", {}).items():
            specification = cache["specification"]
            from ..config import ChemicalConfig
            if specification.get("fingerprint") == "maccs" and set(specification) == {"fingerprint", "bits"}:
                cfg = ChemicalConfig(fingerprint="maccs", radius=0, fingerprint_bits=specification["bits"])
            elif specification.get("fingerprint") == "morgan" and set(specification) == {"fingerprint", "radius", "bits", "bond_types", "chirality"}:
                cfg = ChemicalConfig(fingerprint="morgan", radius=specification["radius"], fingerprint_bits=specification["bits"],
                    bond_types=specification["bond_types"], chirality=specification["chirality"])
            else:
                raise ValueError("Unsupported fingerprint cache specification")
            if cfg.fingerprint_spec != specification:
                raise ValueError("Fingerprint cache specification differs from its parameters")
            actual_key = hashlib.sha256(json.dumps(specification, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
            width = cache["bytes_per_fingerprint"]
            if actual_key != key or type(width) is not int or width != (specification["bits"] + 7) // 8:
                raise ValueError("Fingerprint specification/key/width mismatch")
            relative = cache["file"]
            path = (self.directory / relative).resolve()
            if relative not in manifest["files"] or not path.is_relative_to(self.directory):
                raise ValueError("Fingerprint cache is not checksummed inside its bundle")
            if path.stat().st_size != manifest["reference_count"] * width:
                raise ValueError("Fingerprint cache size/order mismatch")
            paths[key] = path
        return paths

    def _load_overlay(self, expected_index_sha256):
        manifest = self.manifest
        if manifest["rdkit_version"] != rdBase.rdkitVersion:
            raise ValueError("RDKit version differs from the frozen fingerprint overlay")
        for relative, expected in manifest["files"].items():
            path = (self.directory / relative).resolve()
            if not path.is_relative_to(self.directory) or not path.is_file() or sha256(path) != expected:
                raise ValueError("Overlay file/checksum mismatch: " + relative)
        extra_paths = self._validate_caches(manifest)
        base_info = manifest["base_reference"]
        base_path = (self.directory / base_info["path"].replace("\\", "/")).resolve()
        base_manifest_path = base_path / "manifest.json"
        if base_path == self.directory or sha256(base_manifest_path) != base_info["manifest_sha256"]:
            raise ValueError("Overlay base manifest checksum mismatch")
        base_manifest = json.loads(base_manifest_path.read_text(encoding="utf-8"))
        if base_manifest.get("schema_version") != 1:
            raise ValueError("Fingerprint overlays must reference an immutable schema-1 base")
        base = ReferenceData(base_path, expected_index_sha256=expected_index_sha256)
        try:
            if manifest["reference_count"] != base.manifest["reference_count"] or manifest["protein_index"] != base.manifest["protein_index"]:
                raise ValueError("Overlay reference/index binding differs from its base")
            if set(extra_paths) & set(base._cache_paths):
                raise ValueError("Overlay may add fingerprints but may not replace a base cache")
            self._base = base
            for name in ("protein_index", "connection", "ligands", "id_to_position", "associations"):
                setattr(self, name, getattr(base, name))
            self._cache_paths = {**base._cache_paths, **extra_paths}
            self.manifest = {**base.manifest, **manifest,
                "fingerprints": {**base.manifest.get("fingerprints", {}), **manifest.get("fingerprints", {})}}
            self._fingerprints = {}
        except Exception:
            base.close()
            raise

    def fingerprints(self, config):
        key = config.fingerprint_key
        if key not in self._fingerprints:
            cache = self.manifest.get("fingerprints", {}).get(key)
            if cache:
                if cache["specification"] != config.fingerprint_spec:
                    raise ValueError("Fingerprint metadata do not match the requested configuration")
                width = cache["bytes_per_fingerprint"]
                path = self._cache_paths[key]
                if path.stat().st_size != len(self.ligands) * width:
                    raise ValueError("Fingerprint cache size/order mismatch")
                if self.ligands:
                    raw = np.memmap(path, dtype="u1", mode="r", shape=(len(self.ligands), width))
                    fingerprints = [reload_fingerprint(row.tobytes()) for row in raw]
                else:
                    fingerprints = []
            else:
                # A custom configuration uses the same generator, without changing the reference or writing data.
                fingerprints = [reload_fingerprint(binary_fingerprint(generate_fingerprint(parse_smiles(r.smiles), config)))
                                for r in self.ligands]
            self._fingerprints[key] = fingerprints
        return self._fingerprints[key]

    def exclusions(self, smiles, mol, query_id=None):
        """Replay the Phase II identity rules; normalization is used only for exclusion."""
        try:
            uncharger = rdMolStandardize.Uncharger()
            neutral = Chem.MolToInchiKey(uncharger.uncharge(rdMolStandardize.FragmentParent(mol))).split("-")[0]
            original = Chem.MolToInchiKey(mol).split("-")[0]
            if not neutral or not original:
                raise ValueError("Empty query identity key")
        except Exception as error:
            raise ValueError("Cannot resolve query identity; prediction is stopped rather than bypassing exclusions") from error
        parents = set()
        keys = {neutral}
        known = self.connection.execute(
            "SELECT ligand_id,parent_id,connectivity FROM known_queries WHERE smiles=?", (smiles,)).fetchall()
        if query_id is not None:
            row = self.connection.execute("SELECT parent_id,connectivity FROM molecules WHERE ligand_id=?", (query_id,)).fetchone()
            if row is None:
                raise ValueError("Query identifier is absent from the ChEMBL34 identity catalogue")
            if not any(r[0] == query_id for r in known) and row[1] not in {original, neutral}:
                raise ValueError("Query SMILES does not match the supplied query identifier")
            parents.add(row[0])
            if row[1]:
                keys.add(row[1])
        elif known:
            # These are identity metadata only; no saved similarities, labels or predictions are consulted.
            parents.update(r[1] for r in known)
            keys.update(r[2] for r in known if r[2])
        else:
            keys.add(original)
            parents.update(r[0] for r in self.connection.execute(
                "SELECT DISTINCT parent_id FROM molecules WHERE connectivity=?", (original,)))
        excluded_ids = set()
        for key in keys:
            excluded_ids.update(r[0] for r in self.connection.execute(
                "SELECT ligand_id FROM molecules WHERE connectivity=?", (key,)))
        for parent in parents:
            excluded_ids.update(r[0] for r in self.connection.execute(
                "SELECT ligand_id FROM molecules WHERE parent_id=?", (parent,)))
        if query_id:
            excluded_ids.add(query_id)
        positions = {self.id_to_position[x] for x in excluded_ids if x in self.id_to_position}
        positions.update(r[0] for r in self.connection.execute("SELECT position FROM reference WHERE smiles=?", (smiles,)))
        for key in keys:
            positions.update(r[0] for r in self.connection.execute(
                "SELECT position FROM reference WHERE neutral_connectivity=?", (key,)))
        return tuple(sorted(positions))

    def close(self):
        if self._base is not None:
            self._base.close()
        else:
            self.connection.close()
        self._fingerprints.clear()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

def create_identity_schema(connection):
    """Schema shared by the reference exporter and explicitly synthetic test fixtures."""
    connection.executescript("""
        CREATE TABLE reference(position INTEGER PRIMARY KEY,ligand_id TEXT UNIQUE,smiles TEXT,
            protein_columns TEXT,neutral_connectivity TEXT);
        CREATE TABLE molecules(ligand_id TEXT PRIMARY KEY,parent_id TEXT,connectivity TEXT);
        CREATE TABLE known_queries(ligand_id TEXT PRIMARY KEY,smiles TEXT,parent_id TEXT,connectivity TEXT);
    """)

def index_identity_schema(connection):
    connection.executescript("""
        CREATE INDEX molecules_connectivity ON molecules(connectivity);
        CREATE INDEX molecules_parent ON molecules(parent_id);
        CREATE INDEX reference_smiles ON reference(smiles);
        CREATE INDEX reference_neutral ON reference(neutral_connectivity);
        CREATE INDEX known_query_smiles ON known_queries(smiles);
    """)

def reference_neutral_key(smiles, mol=None):
    # Exactly the Phase II conditional reference identity normalization, not new fingerprint standardization.
    if "." not in smiles and not re.search(r"\[[^\]]*[+-]", smiles):
        return None
    mol = parse_smiles(smiles) if mol is None else mol
    key = Chem.MolToInchiKey(rdMolStandardize.Uncharger().uncharge(rdMolStandardize.FragmentParent(mol))).split("-")[0]
    if not key:
        raise ValueError("Reference identity normalization failed; do not silently drop or retain this ligand")
    return key
