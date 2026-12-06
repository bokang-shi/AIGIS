"""Explicit compact target index and gapped original global-network index."""
from dataclasses import dataclass
import hashlib
import json
import numpy as np

@dataclass(frozen=True)
class ProteinRecord:
    vector_index: int
    global_index: int
    chembl_target_id: str
    uniprot_accession: str
    gene_symbol: str

def index_digest(records):
    rows = [[r.vector_index, r.global_index, r.chembl_target_id, r.uniprot_accession, r.gene_symbol] for r in records]
    return hashlib.sha256(json.dumps(rows, ensure_ascii=True, separators=(",", ":")).encode()).hexdigest()

class ProteinIndex:
    def __init__(self, records, global_size, global_order_sha256, expected_sha256=None):
        self.records = tuple(records)
        if [r.vector_index for r in self.records] != list(range(len(self.records))):
            raise ValueError("Compact vector positions must preserve contiguous file order")
        self.global_indices = np.array([r.global_index for r in self.records], dtype=np.int64)
        if len(set(self.global_indices)) != len(self.records) or (self.global_indices < 0).any() or (self.global_indices >= global_size).any():
            raise ValueError("Invalid or duplicated original global indices")
        for key in ("chembl_target_id", "uniprot_accession"):
            if len({getattr(r, key) for r in self.records}) != len(self.records):
                raise ValueError("Protein identifiers must be unambiguous")
        self.global_indices.setflags(write=False)
        self.global_size = int(global_size)
        self.global_order_sha256 = global_order_sha256
        self.sha256 = index_digest(self.records)
        if expected_sha256 is not None and self.sha256 != expected_sha256:
            raise ValueError("Protein index checksum mismatch")

    def to_global(self, compact):
        compact = np.asarray(compact)
        if compact.shape != (len(self.records),):
            raise ValueError("Chemical vector does not match the compact protein index")
        result = np.zeros(self.global_size, dtype=compact.dtype)
        result[self.global_indices] = compact
        return result

    def assert_network_index(self, *, global_order_sha256, shape, target_indices=None):
        if global_order_sha256 != self.global_order_sha256:
            raise ValueError("Network global protein-order checksum mismatch")
        if tuple(shape) == (self.global_size, self.global_size):
            if target_indices is not None:
                raise ValueError("Specify target_indices for a compact network only")
            return
        if tuple(shape) != (len(self.records), len(self.records)) or target_indices is None:
            raise ValueError("Network shape/index metadata are incompatible")
        if not np.array_equal(target_indices, self.global_indices):
            raise ValueError("Network compact target ordering mismatch")
