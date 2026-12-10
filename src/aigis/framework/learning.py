"""Generic opt-in sklearn integration. Historical recipes belong to explicit profiles."""
import importlib.metadata
import json
from pathlib import Path
import numpy as np
from .artifacts import Artifact, digest

class ResearchRanker:
    def __init__(self, model, target_hash, schema, architecture, extra, training_groups, column_names):
        self.model = model; self.target_hash = target_hash; self.schema = tuple(map(tuple, schema))
        self.architecture = architecture; self.extra = tuple(extra); self.training_groups = tuple(training_groups)
        self.column_names = {name: tuple(column_names[name]) for name, _ in self.schema}

    def scores(self, bundle):
        matrix, schema = bundle.matrix(self.architecture, self.extra)
        if bundle.target_hash != self.target_hash or schema != self.schema or any(bundle.column_names[name] != names for name, names in self.column_names.items()):
            raise ValueError('Model target order or feature names/dimensions differ from the input')
        if not np.array_equal(self.model.classes_, [0, 1]): raise ValueError('Model must expose binary relevance classes [0,1]')
        return self.model.predict_proba(matrix)[:, 1]

    def predict(self, bundle, *, top_k=10):
        if type(top_k) is not int or top_k < 0: raise ValueError('top_k must be a nonnegative target budget')
        score = self.scores(bundle); rankings = {}; evidence = []
        for query in dict.fromkeys(bundle.query_ids):
            rows = np.flatnonzero(bundle.query_ids == query)
            rows = rows[np.lexsort((bundle.target_columns[rows], -score[rows]))]
            rankings[str(query)] = [bundle.target_ids[t] for t in bundle.target_columns[rows[:top_k]]]
            evidence.extend({'query': str(query), 'target': bundle.target_ids[bundle.target_columns[r]], 'score': float(score[r])} for r in rows)
        return {'rankings': rankings, 'evidence': evidence, 'score_semantics': 'training-label relevance, not calibrated binding probability'}

    def save(self, directory, target_ids, *, provenance):
        from .artifacts import write_artifact, order_digest
        import joblib
        if order_digest(target_ids) != self.target_hash:
            raise ValueError('Model target ordering differs from supplied target_ids')
        root = Path(directory)
        artifact = write_artifact(root, 'model', {'schema_widths': np.array([n for _, n in self.schema])}, target_ids,
                                  provenance=provenance, metadata={'architecture': self.architecture, 'extra': self.extra,
                                  'schema': self.schema, 'column_names': self.column_names, 'sklearn_version': importlib.metadata.version('scikit-learn')})
        joblib.dump(self, root / 'model.joblib', compress=3)
        artifact.manifest['files']['model.joblib'] = {'bytes': (root / 'model.joblib').stat().st_size, 'sha256': digest(root / 'model.joblib')}
        (root / 'manifest.json').write_text(json.dumps(artifact.manifest, indent=2) + '\n', encoding='utf-8')

    @classmethod
    def load(cls, directory, *, trusted=False):
        if not trusted: raise ValueError('Model loading can execute code; pass trusted=True only for a trusted local artifact')
        import joblib
        artifact = Artifact(directory, expected_kind='model')
        if 'model.joblib' not in artifact.manifest['files']:
            raise ValueError('Model payload is not declared in its manifest')
        if artifact.manifest['metadata']['sklearn_version'] != importlib.metadata.version('scikit-learn'):
            raise ValueError('Model scikit-learn version differs; use its recorded environment')
        model = joblib.load(artifact.path('model.joblib'))
        if not isinstance(model, cls) or model.target_hash != artifact.manifest['target_order_sha256'] or model.schema != tuple(map(tuple, artifact.manifest['metadata']['schema'])) or model.architecture != artifact.manifest['metadata']['architecture'] or model.extra != tuple(artifact.manifest['metadata']['extra']):
            raise ValueError('Model contents do not match its manifest')
        if model.column_names != {k: tuple(v) for k,v in artifact.manifest['metadata']['column_names'].items()}:
            raise ValueError('Model feature columns do not match its manifest')
        return model

def train_ranker(bundle, labels, *, architecture='D', extra=(), learner='logistic', parameters=None,
                 training_roles=('train',), sample_weight=None):
    """No tuning or hidden fallback. Explicit role and group checks precede fitting."""
    if not training_roles or not set(training_roles) <= {'train', 'development', 'reference'}:
        raise ValueError('Only explicit train/development/reference roles may fit research models')
    labels = np.asarray(labels)
    if labels.shape != (len(bundle.query_ids),) or not np.isin(labels, [0, 1]).all():
        raise ValueError('Aligned binary labels are required; retain their source interpretation')
    selected = np.isin(bundle.roles, training_roles)
    if not selected.any() or len(set(labels[selected])) != 2: raise ValueError('Training role needs both relevance classes')
    if set(bundle.groups[selected]) & set(bundle.groups[~selected]): raise ValueError('Training and held roles share a group')
    X, schema = bundle.matrix(architecture, extra)
    params = dict(parameters or {})
    try:
        if learner == 'logistic':
            from sklearn.linear_model import LogisticRegression
            from sklearn.pipeline import Pipeline
            from sklearn.preprocessing import StandardScaler
            model = Pipeline([('scale', StandardScaler()), ('classifier', LogisticRegression(**params))])
        elif learner == 'histogram_gradient_boosting':
            from sklearn.ensemble import HistGradientBoostingClassifier
            model = HistGradientBoostingClassifier(**{'early_stopping': False, **params})
        else: raise ValueError('Unknown research learner: ' + learner)
    except ImportError as error:
        raise ImportError('Research training requires the optional aigis[ml] dependencies') from error
    weights = None if sample_weight is None else np.asarray(sample_weight)
    if weights is not None and (weights.shape != labels.shape or not np.isfinite(weights).all() or (weights < 0).any() or weights[selected].sum() <= 0):
        raise ValueError('Sample weights must be finite nonnegative aligned values with training mass')
    kwargs = {} if weights is None else ({'scale__sample_weight': weights[selected], 'classifier__sample_weight': weights[selected]} if learner == 'logistic' else {'sample_weight': weights[selected]})
    model.fit(X[selected], labels[selected], **kwargs)
    return ResearchRanker(model, bundle.target_hash, schema, architecture, extra, sorted(set(bundle.groups[selected])), bundle.column_names)
