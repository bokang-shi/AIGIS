"""Versioned local data interchange. No acquisition or executable deserialization."""
from pathlib import Path
import hashlib
import json
import numpy as np

def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()

def order_digest(ids):
    ids = tuple(ids)
    if not ids or any(not isinstance(x, str) or not x for x in ids) or len(set(ids)) != len(ids):
        raise ValueError('Target IDs must be nonempty, unique strings in declared order')
    return hashlib.sha256(json.dumps(ids, separators=(',', ':')).encode()).hexdigest()

class Artifact:
    def __init__(self, directory, *, expected_kind=None):
        self.root = Path(directory).resolve()
        self.manifest = json.loads((self.root / 'manifest.json').read_text(encoding='utf-8'))
        if self.manifest.get('schema_version') != 1:
            raise ValueError('Unsupported artifact schema_version')
        if expected_kind is not None and self.manifest.get('kind') != expected_kind:
            raise ValueError('Artifact kind does not match the requested operation')
        if self.manifest.get('maturity') not in ('stable', 'research', 'experimental', 'archived'):
            raise ValueError('Artifact must declare scientific maturity')
        self.target_ids = tuple(self.manifest['target_ids'])
        if order_digest(self.target_ids) != self.manifest['target_order_sha256']:
            raise ValueError('Target order checksum mismatch')
        if not self.manifest.get('provenance'):
            raise ValueError('Artifact provenance is required')
        if not self.manifest.get('files'):
            raise ValueError('Artifact file checksums are required')
        for name, record in self.manifest['files'].items():
            path = self.path(name)
            if path.stat().st_size != record['bytes'] or digest(path) != record['sha256']:
                raise ValueError('Artifact file checksum mismatch: ' + name)

    def path(self, name):
        relative = Path(name)
        path = (self.root / relative).resolve()
        if relative.is_absolute() or path == self.root or self.root not in path.parents:
            raise ValueError('Artifact path escapes its data directory')
        return path

    def arrays(self):
        if 'arrays.npz' not in self.manifest['files']:
            raise ValueError('No arrays.npz declared in this artifact')
        with np.load(self.path('arrays.npz'), allow_pickle=False) as archive:
            return {name: archive[name] for name in archive.files}

def write_artifact(directory, kind, arrays, target_ids, *, provenance, maturity='research', metadata=None):
    root = Path(directory)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError('Artifact destination must be new or empty')
    target_ids = tuple(target_ids)
    target_hash = order_digest(target_ids)
    if not provenance or maturity not in ('stable', 'research', 'experimental', 'archived'):
        raise ValueError('Valid provenance and maturity are required')
    converted = {name: np.asarray(value) for name, value in arrays.items()}
    if any(value.dtype.hasobject for value in converted.values()):
        raise ValueError('Object/pickle arrays are not supported')
    root.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(root / 'arrays.npz', **converted)
    path = root / 'arrays.npz'
    record = {'schema_version': 1, 'kind': kind, 'maturity': maturity,
              'target_ids': list(target_ids), 'target_order_sha256': target_hash,
              'provenance': provenance, 'metadata': metadata or {},
              'files': {'arrays.npz': {'bytes': path.stat().st_size, 'sha256': digest(path)}}}
    (root / 'manifest.json').write_text(json.dumps(record, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return Artifact(root, expected_kind=kind)
