"""Explicit aligned graph utilities; no implicit biological equivalence claims."""
import numpy as np
from .artifacts import Artifact, order_digest, write_artifact

class ProteinGraph:
    def __init__(self, target_ids, weights, *, provenance, parameters=None):
        self.target_ids = tuple(target_ids); order_digest(self.target_ids)
        self.weights = np.asarray(weights, dtype=float).copy()
        n = len(self.target_ids)
        if self.weights.shape != (n, n) or not np.isfinite(self.weights).all() or (self.weights < 0).any():
            raise ValueError('Graph must be a finite nonnegative square matrix in target order')
        if not provenance:
            raise ValueError('Graph provenance is required')
        self.provenance = provenance; self.parameters = parameters or {}

    @classmethod
    def from_edges(cls, target_ids, edges, *, provenance, directed=True, self_edges=False):
        ids = tuple(target_ids); order_digest(ids); columns = {t: i for i, t in enumerate(ids)}
        weights = np.zeros((len(ids), len(ids)))
        for source, destination, weight in edges:
            if source not in columns or destination not in columns:
                raise ValueError('Edge contains an unknown target ID')
            if not np.isfinite(weight) or weight < 0:
                raise ValueError('Edge weights must be finite and nonnegative')
            i, j = columns[source], columns[destination]
            if i == j and not self_edges:
                raise ValueError('Self-edge requires self_edges=True')
            weights[i, j] = max(weights[i, j], weight)
            if not directed: weights[j, i] = max(weights[j, i], weight)
        return cls(ids, weights, provenance=provenance, parameters={'directed': directed, 'self_edges': self_edges, 'duplicates': 'maximum'})

    def normalized(self, neighbours=None):
        if neighbours is not None and (type(neighbours) is not int or neighbours < 0):
            raise ValueError('Graph neighbourhood must be a nonnegative integer')
        weights = self.weights.copy()
        if neighbours is not None:
            for row in weights:
                order = np.lexsort((np.arange(len(row)), -row)); row[order[neighbours:]] = 0
        denominator = weights.sum(1, keepdims=True)
        return np.divide(weights, denominator, out=np.zeros_like(weights), where=denominator > 0)

    def propagate(self, evidence, *, neighbours=None):
        if tuple(evidence.target_ids) != self.target_ids:
            raise ValueError('Graph and evidence target order differ; explicit remapping is required')
        return self.normalized(neighbours) @ evidence.values

    def save(self, directory):
        return write_artifact(directory, 'graph', {'weights': self.weights}, self.target_ids,
                              provenance=self.provenance, maturity='experimental', metadata=self.parameters)

    @classmethod
    def load(cls, directory):
        artifact = Artifact(directory, expected_kind='graph')
        return cls(artifact.target_ids, artifact.arrays()['weights'], provenance=artifact.manifest['provenance'], parameters=artifact.manifest['metadata'])

def annotation_graph(target_ids, annotations, *, provenance):
    """Jaccard over supplied annotations, not an inferred binding relationship."""
    ids = tuple(target_ids)
    if set(annotations) != set(ids): raise ValueError('Annotations must explicitly cover every target, including empty sets')
    weights = np.zeros((len(ids), len(ids)))
    for i, a in enumerate(ids):
        left = set(annotations[a])
        for j in range(i):
            right = set(annotations[ids[j]]); union = left | right
            weights[i, j] = weights[j, i] = len(left & right) / len(union) if union else 0
    return ProteinGraph(ids, weights, provenance=provenance, parameters={'metric': 'jaccard', 'self_edges': False})

def aligned_sequence_graph(target_ids, sequences, *, provenance):
    """Identity over shared known aligned positions; no alignment is silently performed."""
    ids = tuple(target_ids)
    if set(sequences) != set(ids) or len({len(sequences[t]) for t in ids}) != 1:
        raise ValueError('Supply one explicitly aligned sequence per target')
    weights = np.zeros((len(ids), len(ids)))
    for i, a in enumerate(ids):
        for j in range(i):
            pairs = [(x, y) for x, y in zip(sequences[a], sequences[ids[j]]) if x not in '-_X?' and y not in '-_X?']
            weights[i, j] = weights[j, i] = sum(x == y for x, y in pairs) / len(pairs) if pairs else 0
    return ProteinGraph(ids, weights, provenance=provenance, parameters={'metric': 'shared_aligned_position_identity', 'alignment_performed': False})
