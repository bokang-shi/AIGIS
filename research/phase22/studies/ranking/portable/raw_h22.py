"""Research-only ordering after the historical H guards.

Callers provide the authenticated pre-ranking offers. The public ten-column
prediction output lacks the adapter fields needed for this operation.
One call represents one complete eligible library or independent batch.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from scipy.special import expit

if __package__:
    from . import rival_select22 as ranking
else:
    import rival_select22 as ranking


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _bytes(path, digest):
    path = Path(path)
    _require(isinstance(digest, str) and re.fullmatch('[0-9a-f]{64}', digest),
             'Expected a SHA-256 digest from a trusted source')
    _require(path.is_file() and not path.is_symlink(), 'Expected a regular file')
    data = path.read_bytes()
    _require(hashlib.sha256(data).hexdigest() == digest, 'File digest mismatch')
    return data


def read_offers(path, sha256):
    """Read a private, externally verified H packet without executable objects."""
    import io
    with np.load(io.BytesIO(_bytes(path, sha256)), allow_pickle=False) as data:
        return dict(data)


def _order(values, n, eligible):
    _require(values.shape == (n, 10) and values.dtype.kind in 'iu', 'Expected ten integer IDs')
    _require(np.isin(values, eligible).all() and (np.diff(np.sort(values, axis=1), axis=1) > 0).all(),
             'Repeated or unsupported target')


def _molecular(fields, eligible, joint):
    names = {'q', 'axis', 'ids', 'logit', 'initial', 'text'}
    if joint:
        names.update(('owner', 'rep', 'peer', 'atom'))
    _require(set(fields) == names, 'Supply exactly the accepted fields for this prediction strategy')
    q, axis, ids, logits, initial, text = (
        np.asarray(fields[k]) for k in ('q', 'axis', 'ids', 'logit', 'initial', 'text'))
    n = len(q)
    _require(q.shape == (n,) and q.dtype.kind in 'iu' and 1 <= n <= 5120 and (q >= 0).all()
             and np.all(q[1:] > q[:-1]), 'Request positions must be unique and increasing')
    _require(axis.shape == (2117,) and axis.dtype.kind in 'iu' and (axis >= 0).all()
             and np.all(axis[1:] > axis[:-1]) and np.array_equal(axis, eligible),
             'Wrong established target axis')
    _require(ids.shape == (n, 72) and ids.dtype.kind in 'iu' and ids.min() >= -1,
             'Wrong H candidate slots')
    valid = ids >= 0
    _require((valid.sum(1) >= 16).all() and np.isin(ids[valid], axis).all(), 'Invalid nominee')
    ordered = np.sort(ids, axis=1)
    _require(not np.any((ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, :-1] >= 0)),
             'Repeated H nominee')
    _require(logits.shape == (n, 72, 2, 4) and logits.dtype.kind == 'f'
             and np.isfinite(logits).all() and not logits[~valid].any(),
             'Expected finite H adapter logits with zero-filled padding')
    _require(text.shape == (n,) and text.dtype.kind == 'U'
             and all(s and not any(c.isspace() for c in s) for s in text), 'Invalid canonical strings')
    _order(initial, n, axis)
    return q, text.tolist(), ids, expit(logits[:, :, :, :3].astype('f8')), initial


class RawOrdering:
    """Apply the role-free four-fit average or one explicitly omitted development role."""

    def __init__(self, assets, *, graph_sha256, ranking_sha256, held_role=None, threads=1):
        if __package__:
            from . import graph_nomination22 as graph
        else:
            import graph_nomination22 as graph
        _require(held_role is None or (type(held_role) is int and held_role in range(4)),
                 'Invalid omission role')
        _require(type(threads) is int and threads >= 1, 'Use a positive CPU thread count')
        root = Path(assets)
        self.graph_program = graph
        self.card = json.loads(_bytes(root/'graph'/'manifest.json', graph_sha256))
        self.graph = graph.load(root/'graph', graph_sha256)
        digest = hashlib.sha256(np.ascontiguousarray(self.graph.eligible).view('u1')).hexdigest()
        _require(digest == self.card['target'], 'Unexpected ordered target axis')
        self.model = ranking.load(root/'ranking', ranking_sha256, role=held_role)
        self.roles = tuple(range(4)) if held_role is None else (held_role,)
        self.threads = threads
        self.root = root

    def _rank(self, kind, initial, ids, triplet, proposal, routes=None):
        out = ranking.issue(self.model, kind, initial.copy(), self.graph.eligible, ids,
                            triplet, proposal, self.graph.prior, routes=routes, threads=self.threads)
        lock = 1 if kind == 'independent' else 3
        _order(out, len(initial), self.graph.eligible)
        _require(np.array_equal(initial[:, :lock], out[:, :lock])
                 and np.array_equal(np.sort(initial, axis=1), np.sort(out, axis=1)),
                 'Protected prefix or ten-target set changed')
        return out

    def independent(self, fields):
        """Calculate a proposal directly from each input and protect its leading target."""
        q, text, ids, p, initial = _molecular(fields, self.graph.eligible, False)
        proposal = self.graph_program.nominate(self.graph, text, chunk=64)
        ranked = self._rank('independent', initial, ids, p[:, :, 0], proposal)
        return dict(q=q, proposal=proposal, parent=initial, targets=ranked)

    def _posterior(self, fields):
        import lightgbm as gb
        _require(gb.__version__ == '4.6.0', 'Use the reference LightGBM version')
        result = []
        for k in self.roles:
            models = {}
            for field in fields:
                name = field + '.txt.gz'
                data = _bytes(self.root/'community'/f'f{k}'/name, self.card['role'][str(k)][name])
                models[field] = gb.Booster(model_str=gzip.decompress(data).decode('utf8'))
            result.append(models)
        return result

    def joint(self, fields):
        """Use only the actual eligible owners of this entire submitted library."""
        import networkx as nx
        import rdkit
        if __package__:
            from . import chemical87 as chemistry
            from . import community_posterior22 as posterior
            from . import community_admission22 as policy
        else:
            import chemical87 as chemistry
            import community_posterior22 as posterior
            import community_admission22 as policy
        _require(nx.__version__ == '3.6.1' and rdkit.__version__ == '2024.03.4',
                 'Use the recorded NetworkX and RDKit versions')
        q, text, ids, p, initial = _molecular(fields, self.graph.eligible, True)
        owner, reps, previous, atoms = (np.asarray(fields[k]) for k in ('owner', 'rep', 'peer', 'atom'))
        n = len(q)
        _require(owner.shape == (n,) and reps.ndim == 1 and len(reps) >= 29
                 and len(np.unique(owner)) == len(reps) and owner.dtype.kind in 'iu'
                 and reps.dtype.kind in 'iu' and reps.min() >= 0 and reps.max() < n
                 and len(np.unique(owner[reps])) == len(reps), 'Incomplete eligible owner mapping')
        _require(previous.dtype.kind in 'iu' and previous.shape == (n, 12)
                 and atoms.dtype.kind in 'iu' and atoms.shape == (n, 22), 'Wrong historical or atom peers')
        proposal = self.graph_program.nominate(self.graph, text, chunk=64)
        _, edges, weights = chemistry.build(text, owner, reps, workers=max(1, self.threads - 1))
        _require(np.array_equal(edges['pair'][:, :22], atoms), 'The signed H atom graph did not reproduce')
        contacts = posterior.prepare(owner, reps, edges, weights, previous)
        models = self._posterior(posterior.HEADS)
        combined, biological = p[:, :, 0], p[:, :, 1]
        controls = dict(combined=combined, biological=biological, average=(combined + biological) * .5)
        community = {}
        for name, triplet in controls.items():
            outputs = [posterior.estimate(
                contacts, models=m, ids=ids, eligible=self.graph.eligible, prior=self.graph.prior,
                proposal=proposal, triplet=triplet, scale='probability', threads=self.threads,
                feature_names=self.graph.feature_names) for m in models]
            panel = outputs[0]['panel']
            _require(all(np.array_equal(panel, result['panel']) for result in outputs),
                     'Role-dependent target membership')
            scores = {field: np.mean([r[field] for r in outputs], axis=0, dtype='f8').astype('f')
                      for field in posterior.HEADS}
            chosen = policy.issue(initial, panel=panel, **scores, eligible=self.graph.eligible,
                                  policy='primary_secondary')
            _order(chosen, n, self.graph.eligible)
            _require(np.array_equal(chosen[:, :3], initial[:, :3]), 'Community changed a protected target')
            community[name] = chosen
        reranked = self._rank('joint', initial, ids, combined, proposal, contacts)
        extended = self._rank('community', community['combined'], ids, combined, proposal, contacts)
        return dict(q=q, proposal=proposal, parent=initial, targets=reranked,
                    community=community, community_targets=extended)
