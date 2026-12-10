from dataclasses import dataclass
import numpy as np
from .artifacts import Artifact, order_digest, write_artifact

@dataclass(frozen=True)
class EvidenceVector:
    name: str
    target_ids: tuple
    values: np.ndarray
    provenance: str
    maturity: str = 'experimental'

    def __post_init__(self):
        order_digest(self.target_ids)
        values = np.asarray(self.values, dtype=float)
        if values.shape != (len(self.target_ids),) or not np.isfinite(values).all():
            raise ValueError('Evidence vector must be finite and aligned to target_ids')
        if not self.name or not self.provenance:
            raise ValueError('Evidence name and provenance are required')
        values = values.copy(); values.setflags(write=False)
        object.__setattr__(self, 'values', values)

class FeatureBundle:
    """Candidate-row features with explicit ordering, grouping and role metadata.

    C/M/R denote block roles, not fixed historical feature recipes.
    Extra named blocks require explicit selection. Missing blocks never fall back.
    """
    def __init__(self, target_ids, query_ids, target_columns, blocks, *, groups, roles, provenance, column_names=None):
        self.target_ids = tuple(target_ids)
        self.target_hash = order_digest(self.target_ids)
        self.query_ids = np.asarray(query_ids, dtype=str)
        self.target_columns = np.asarray(target_columns)
        self.groups = np.asarray(groups, dtype=str)
        self.roles = np.asarray(roles, dtype=str)
        n = len(self.query_ids)
        if self.query_ids.ndim != 1 or self.target_columns.shape != (n,) or self.groups.shape != (n,) or self.roles.shape != (n,):
            raise ValueError('Row identities, target columns, groups and roles must align')
        if self.target_columns.dtype.kind not in 'iu' or (self.target_columns < 0).any() or (self.target_columns >= len(self.target_ids)).any():
            raise ValueError('Target columns must be integer positions in target_ids')
        if any(not x for x in self.query_ids) or any(not x for x in self.groups) or any(not x for x in self.roles):
            raise ValueError('Empty query, group or role is not permitted')
        if len(set(zip(self.query_ids.tolist(), self.target_columns.tolist()))) != n:
            raise ValueError('Duplicate query-target rows')
        for q in set(self.query_ids):
            selected = self.query_ids == q
            if len(set(self.groups[selected])) != 1 or len(set(self.roles[selected])) != 1:
                raise ValueError('A query must have one group and one role')
        self.blocks = {}
        for name, values in blocks.items():
            values = np.asarray(values)
            if values.dtype.kind != 'f': values = values.astype(np.float32)
            if not isinstance(name, str) or not name or name.startswith('__') or values.ndim != 2 or values.shape[0] != n or not values.shape[1] or not np.isfinite(values).all():
                raise ValueError('Feature block must be a finite nonempty matrix: ' + str(name))
            self.blocks[name] = values
        if not self.blocks or not provenance:
            raise ValueError('Feature blocks and provenance are required')
        self.provenance = provenance
        if column_names is not None and set(column_names) != set(self.blocks):
            raise ValueError('Column names must cover every feature block exactly')
        self.column_names = {name: tuple(column_names[name]) if column_names is not None else tuple(str(i) for i in range(value.shape[1])) for name, value in self.blocks.items()}
        for name, names in self.column_names.items():
            if len(names) != self.blocks[name].shape[1] or len(set(names)) != len(names) or any(not isinstance(x, str) or not x for x in names):
                raise ValueError('Feature column names must be unique nonempty strings in declared order')

    def matrix(self, architecture='D', extra=()):
        parts = {'A': ('C',), 'B': ('C', 'M'), 'C': ('C', 'R'), 'D': ('C', 'M', 'R')}
        if architecture not in parts:
            raise ValueError('architecture must be A, B, C or D')
        names = parts[architecture] + tuple(extra)
        if len(names) != len(set(names)):
            raise ValueError('Repeated evidence block')
        missing = [name for name in names if name not in self.blocks]
        if missing:
            raise ValueError('Required feature blocks missing: ' + ', '.join(missing))
        schema = tuple((name, self.blocks[name].shape[1]) for name in names)
        return np.column_stack([self.blocks[name] for name in names]), schema

    def save(self, directory, *, labels=None, maturity='research'):
        arrays = dict(self.blocks)
        if any(name.startswith('__') for name in arrays):
            raise ValueError('Block names beginning __ are reserved')
        arrays.update(__query=self.query_ids, __target=self.target_columns, __group=self.groups, __role=self.roles)
        if labels is not None:
            labels = np.asarray(labels)
            if labels.shape != (len(self.query_ids),) or not np.isin(labels, [0, 1]).all():
                raise ValueError('Labels must be aligned binary values; 0 need not mean measured inactive')
            arrays['__labels'] = labels
        return write_artifact(directory, 'features', arrays, self.target_ids, provenance=self.provenance, maturity=maturity, metadata={'column_names': self.column_names})

    @classmethod
    def load(cls, directory):
        artifact = Artifact(directory, expected_kind='features'); arrays = artifact.arrays()
        bundle = cls(artifact.target_ids, arrays.pop('__query'), arrays.pop('__target'),
                     {k: v for k, v in arrays.items() if not k.startswith('__')},
                     groups=arrays['__group'], roles=arrays['__role'], provenance=artifact.manifest['provenance'], column_names=artifact.manifest['metadata']['column_names'])
        return bundle, arrays.get('__labels')
