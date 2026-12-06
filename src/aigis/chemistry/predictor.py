"""Reusable Phase II-C chemical evidence and named historical-order control."""
from dataclasses import dataclass, asdict
import numpy as np
from ..config import load_configuration
from ..data.reference import ReferenceData
from .fingerprints import parse_smiles, generate_fingerprint, binary_fingerprint, reload_fingerprint
from .similarity import chemical_similarities
from .retrieval import retrieve_ligands
from .scoring import aggregate_evidence, rank_proteins

@dataclass(frozen=True)
class RetrievedLigand:
    rank: int
    reference_position: int
    ligand_id: str
    similarity: float

@dataclass(frozen=True)
class ProteinPrediction:
    rank: int
    chembl_target_id: str
    uniprot_accession: str
    gene_symbol: str
    global_protein_index: int
    vector_index: int
    chemical_evidence_score: float
    supporting_ligand_count: int
    supporting_ligand_ids: tuple
    supporting_similarities: tuple
    maximum_supporting_similarity: float = 0.
    mean_supporting_similarity: float = 0.
    sum_supporting_similarities: float = 0.

    def to_dict(self):
        return asdict(self)

@dataclass(frozen=True)
class ChemicalEvidence:
    vector: np.ndarray
    predictions: tuple
    retrieved_ligands: tuple
    excluded_reference_positions: tuple
    best_supporting_ranks: np.ndarray
    protein_index_sha256: str
    configuration: object
    supporting_ligand_counts: np.ndarray | None = None
    maximum_similarities: np.ndarray | None = None
    mean_similarities: np.ndarray | None = None
    sum_similarities: np.ndarray | None = None

    def top(self, top_k=None):
        if top_k is not None and (type(top_k) is not int or top_k < 0):
            raise ValueError("top_k must be a nonnegative target budget or None")
        return list(self.predictions if top_k is None else self.predictions[:top_k])

class ChemicalPredictor:
    def __init__(self, reference_path, configuration="aigis_default", *, expected_index_sha256=None):
        self.configuration = load_configuration(configuration)
        self._owns_reference = not isinstance(reference_path, ReferenceData)
        self.reference = ReferenceData(reference_path, expected_index_sha256=expected_index_sha256) if self._owns_reference else reference_path
        self.protein_index = self.reference.protein_index
        if expected_index_sha256 is not None and self.protein_index.sha256 != expected_index_sha256:
            raise ValueError("Protein index does not match the expected checksum")
        self._reference_fingerprints = self.reference.fingerprints(self.configuration)
        self._last_key = None
        self._last_result = None

    def analyze(self, smiles, query_id=None):
        if not isinstance(smiles, str) or not smiles.strip():
            raise ValueError("SMILES must be a nonempty string")
        if query_id is not None and not isinstance(query_id, str):
            raise ValueError("query_id must be a ChEMBL identifier string or None")
        key = (smiles, query_id)
        if key == self._last_key:
            return self._last_result
        mol = parse_smiles(smiles)
        excluded = self.reference.exclusions(smiles, mol, query_id)
        fingerprint = reload_fingerprint(binary_fingerprint(generate_fingerprint(mol, self.configuration)))
        similarities = chemical_similarities(fingerprint, self._reference_fingerprints, self.configuration.similarity)
        positions = retrieve_ligands(similarities, self.configuration.ligand_k, excluded)
        vector, best_rank, support, counts, maxima, means, sums = aggregate_evidence(
            positions, similarities, self.reference.associations,
            len(self.protein_index.records), len(self.reference.ligands),
            self.configuration.scoring, self.configuration.score_normalization)
        # Legacy ordering uses a supported-union indicator; the reusable C vector always retains actual max Dice.
        ranking_scores = np.array([bool(hits) for hits in support], dtype=float) if self.configuration.scoring == "id_order" else vector
        order = rank_proteins(ranking_scores, best_rank, self.protein_index.global_indices,
                              [r.chembl_target_id for r in self.protein_index.records], self.configuration.scoring)
        predictions = []
        for rank, column in enumerate(order, 1):
            row = self.protein_index.records[column]
            hits = support[column]
            predictions.append(ProteinPrediction(rank, row.chembl_target_id, row.uniprot_accession, row.gene_symbol,
                row.global_index, row.vector_index, float(vector[column]), len(hits),
                tuple(self.reference.ligands[pos].ligand_id for pos, _ in hits), tuple(score for _, score in hits),
                float(maxima[column]), float(means[column]), float(sums[column])))
        retrieved = tuple(RetrievedLigand(rank, int(pos), self.reference.ligands[pos].ligand_id, float(similarities[pos]))
                          for rank, pos in enumerate(positions, 1))
        for array in (vector, best_rank, counts, maxima, means, sums):
            array.setflags(write=False)
        result = ChemicalEvidence(vector, tuple(predictions), retrieved, excluded, best_rank,
                                  self.protein_index.sha256, self.configuration, counts, maxima, means, sums)
        self._last_key, self._last_result = key, result
        return result

    def predict(self, smiles, top_k=10, *, query_id=None):
        return self.analyze(smiles, query_id).top(top_k)

    def chemical_evidence(self, smiles, *, query_id=None, global_index=False):
        vector = self.analyze(smiles, query_id).vector
        return self.protein_index.to_global(vector) if global_index else vector.copy()

    def close(self):
        self._last_key, self._last_result = None, None
        if self._owns_reference:
            self.reference.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
