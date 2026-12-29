"""Group-conditional tree fitting on D history. No assay mask or outcomes for receiving molecules."""
from __future__ import annotations
from pathlib import Path
import sys
import os
import time
import json
import hashlib

import numpy as np
import lightgbm as lgb
from scipy.special import expit
from scipy.sparse import csr_matrix
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
HISTORY = Path(os.environ['XX'])
STORE = HISTORY / 'workstation/packets/omission_a/workstation/response/omission_a'
os.environ['AIGIS_RUNTIME'] = str(HISTORY / 'inputs/response/runtime')
sys.path.insert(0, str(HERE.parent / 'modern'))
import response_design19 as r

MATRIX = 'a92fc58aff35319ee5978e60fffd636a049d6a8a5c5b011e2e5645042a029839'
INDEX = 'a3ee4dbc6947bb3631fe5032ebfdc0a30a8c09f9fc7029132b9a0b8e7ffcaf99'
N = 532728
RECEIVERS = 573
THREADS = int(os.environ['THREADS'])
# quantitative, choice within ligand, choice within receptor, crossed interaction
ARMS = {
    'binary': (0., 0., 0., 0., 'none'),
    'quantity': (.27, 0., 0., 0., 'none'),
    'ligand': (.14, .26, 0., 0., 'none'),
    'protein': (.14, 0., .26, 0., 'none'),
    'coupled': (.14, .17, .15, .06, 'none'),
    'opposed': (.08, .12, .08, .24, 'none'),
    'aligned': (.14, .17, .15, .06, 'biology'),
    # This legacy tag changes cavity content only. 'scrambled' is a full protein reassignment.
    'permuted': (.14, .17, .15, .06, 'decoy'),
    'sequence': (.14, .17, .15, .06, 'sequence'),
    'noncavity': (.14, .17, .15, .06, 'no_cavity'),
    'scrambled': (.14, .17, .15, .06, 'reassigned'),
    'doseIC50': (.27, .20, .12, .08, 'none'),
    'doseKd': (.27, .20, .12, .08, 'none'),
    'doseKi': (.27, .20, .12, .08, 'none')
}
SEEDS = (153811, 386321, 345379)


def receptor_pairs(a, seed):
    """Opposite signs within receptor, paper and endpoint, using different scaffolds."""
    use = np.flatnonzero(a.y)
    code = np.column_stack((a.t[use], a.doc[use], a.e[use], a.m[use]))
    key, first, inverse = np.unique(code, axis=0, return_index=True, return_inverse=True)
    inverse = inverse.ravel()
    pure = abs(np.bincount(inverse, weights=a.y[use])) == np.bincount(inverse)
    h = use[first[pure]]
    g = np.unique(key[pure, :3], axis=0, return_inverse=True)[1].ravel()
    sign = a.y[h] > 0
    n_pos = np.bincount(g[sign], minlength=g.max()+1)
    n_neg = np.bincount(g[~sign], minlength=len(n_pos))
    span = n_pos*n_neg
    order = np.argsort(g*2+sign, kind='stable')
    offsets = np.r_[0, (n_pos+n_neg).cumsum()[:-1]]
    repeats = np.minimum(96, span)
    groups = np.repeat(np.arange(len(span)), repeats)
    offset = np.arange(len(groups)) - (repeats.cumsum()-repeats)[groups]
    large = span[groups] > 96
    offset[large] = np.random.default_rng(seed).integers(span[groups[large]])
    i = h[order[offsets[groups]+n_neg[groups]+offset//n_neg[groups]]]
    j = h[order[offsets[groups]+offset%n_neg[groups]]]
    assert np.all((a.y[i] == 1) & (a.y[j] == -1))
    for v in (a.doc, a.t, a.e):
        assert np.all(v[i] == v[j])
    keep = a.scaffold[a.m[i]] != a.scaffold[a.m[j]]
    return np.unique(np.column_stack([i[keep], j[keep], groups[keep]]), axis=0).T


def contrast(edges, groups, endpoint, boost, mass):
    """Each row compares two cells or two crossed differences. L1 curvature bound."""
    groups = np.unique(groups, return_inverse=True)[1].ravel()
    weight = np.bincount(groups)[groups]**-.82
    if boost >= 0:
        weight *= 1.+5.*(endpoint == boost)
    weight *= (N*mass) / weight.sum()
    width = edges.shape[1]
    # For a four-cell difference use the mean difference of the two drugs.
    values = np.tile([2./width, -2./width], edges.size//2)
    mat = csr_matrix((values, edges.ravel(), np.arange(0, edges.size+1, width)), shape=(len(edges), N))
    assert np.max(np.abs(mat.sum(axis=1))) == 0
    return mat, mat.T, abs(mat.T), weight


def load(arm, seed):
    assert r.sha(STORE/'index.json') == INDEX
    card = json.loads((STORE/'index.json').read_bytes())
    assert not card['receiving_labels'] and card['rows'] == N
    assert r.sha(STORE/'evidence.npy') == card['sha'] == MATRIX
    a = r.get_rows(False)
    ref, p, inv = np.unique(a.m*r.T+a.t, return_index=True, return_inverse=True)
    inv = inv.ravel()
    m, t = a.m[p], a.t[p]
    assert len(m) == N and a.n == 323810
    field = np.load(STORE/'evidence.npy', mmap_mode='r')
    assert tuple(field.shape) == (N+RECEIVERS*r.T, 146)
    numeric, ligand, receptor, reversal, modality = ARMS[arm]
    boost = r.CODES.index(arm[4:]) if arm.startswith('dose') else -1
    support = np.bincount(m)[m]**-.34 * (80./(np.bincount(t)[t]+10.))**.13
    support /= support.mean()
    w = support[inv] / np.bincount(inv)[inv]
    if boost >= 0:
        w *= 1.+5.*(a.e == boost)
        w *= N / w.sum()
    yes = np.bincount(inv, weights=w*(a.y > 0), minlength=N)
    no = np.bincount(inv, weights=w*(a.y < 0), minlength=N)
    def find(q, k):
        key = q*r.T+k
        j = np.searchsorted(ref, key)
        assert np.all(ref[j] == key)
        return j
    parts = []
    if ligand or reversal:
        choice, turns = r.cross(a)
    if ligand:
        q, e, t1, t2 = choice.T
        parts.append(contrast(np.column_stack([find(q,t1), find(q,t2)]), q*4+e, e, boost, ligand))
    if receptor:
        i, j, g = receptor_pairs(a, seed)
        parts.append(contrast(np.column_stack([inv[i], inv[j]]), g, a.e[i], boost, receptor))
    if reversal:
        q, u, e, t1, t2 = turns.T
        g = (e*r.T+np.minimum(t1,t2))*r.T+np.maximum(t1,t2)
        parts.append(contrast(np.column_stack([find(q,t1), find(q,t2), find(u,t2), find(u,t1)]), g, e, boost, reversal))
    names = list(card['columns'])
    base = None
    if modality != 'none':
        base = np.asarray(a.bio['biology' if modality == 'reassigned' else modality], dtype=np.float32)
        if modality == 'reassigned':
            support_order = np.argsort(np.bincount(t, minlength=r.T), kind='stable')
            rng = np.random.default_rng(178349)
            perm = np.arange(r.T)
            for ix in np.array_split(support_order, 18):
                order = rng.permutation(ix)
                perm[order] = np.roll(order, 1)
            assert not np.any(perm == np.arange(r.T))
            base = base[perm]
        assert base.shape == (r.T,192)
        names += ['receptor_%03d'%j for j in range(192)]
    def features(start, stop):
        x = np.asarray(field[start:stop], dtype=np.float32)
        if base is not None:
            ids = t[start:stop] if stop <= N else (np.arange(start,stop)-N) % r.T
            x = np.column_stack([x, base[ids]])
        assert np.isfinite(x).all()
        return x
    return SimpleNamespace(yes=yes, total=yes+no, inv=inv, direction=a.c, dose=a.p, weights=w*numeric,
                           numeric=numeric, parts=parts, features=features, names=names, end=len(field))


def objective(batch):
    # Sign logistic loss, one-sided pseudo-Huber constraints, and paired logistic losses.
    # The factor of two in the last curvature term bounds simultaneous cell movement.
    yes, total = batch.yes, batch.total
    target = (batch.dose * 1.85).clip(-7., 7.)
    def gradient(score, _):
        prob = expit(score)
        g = total*prob - yes
        h = total*prob*(1.-prob)
        if batch.numeric:
            err = score[batch.inv]-target
            # A lower bound incurs loss below it, an upper bound only above it.
            weight = batch.weights*(batch.direction * err <= 0.)
            scale = 1./np.sqrt(1.+.25*err**2)
            g += np.bincount(batch.inv, weights=weight*err*scale, minlength=N)
            h += np.bincount(batch.inv, weights=weight*scale**3, minlength=N)
        for matrix, trans, magnitudes, w in batch.parts:
            miss = expit(-(matrix @ score))
            g -= trans @ (w*miss)
            h += magnitudes @ (2.*w*miss*(1.-miss))
        return g, h + 1.e-6
    return gradient


def fit():
    tag, names, seedidx, stages, capacity = sys.argv[1:]
    seed = SEEDS[int(seedidx)]
    rounds = int(stages)
    arm = names.split(',')[int(os.environ['SLOT'])-1]
    start = time.monotonic()
    dest = Path(os.environ['XXII']) / 'models' / 'response' / tag / f'{arm}_{seed}'
    record = dest / 'card.json'
    if record.exists():
        meta = json.loads(record.read_bytes())
        assert meta['script'] == r.sha(Path(__file__)) and meta['rounds'] == rounds
        assert meta['capacity'] == int(capacity) and meta['arm'] == arm and meta['seed'] == seed
        assert all(r.sha(dest/f) == v for f,v in meta['files'].items())
        print('REUSE', tag, arm, seed)
        return
    dest.mkdir(exist_ok=True, parents=True)
    print('BEGIN', arm, seed, lgb.__version__, flush=True)
    data = load(arm, seed)
    params = dict(num_threads=THREADS, num_leaves=int(capacity), learning_rate=.055, max_bin=127,
                  min_data_in_leaf=120, min_sum_hessian_in_leaf=8., feature_fraction=.77,
                  feature_fraction_bynode=.88, lambda_l2=7., lambda_l1=.15, max_depth=13,
                  seed=seed, feature_fraction_seed=seed+3, deterministic=True, force_col_wise=True,
                  verbose=-1, metric='none', objective=objective(data))
    train = lgb.Dataset(data.features(0, N), label=np.zeros(N, dtype='f'), feature_name=data.names)
    comparisons = [len(x[-1]) for x in data.parts]
    print('INPUT', arm, N, len(data.names), comparisons, time.monotonic()-start, flush=True)
    def log(info):
        n = info.iteration+1
        if n == 1 or n % 50 == 0:
            print('ROUND', n, round(time.monotonic()-start, 2), flush=True)
    model = lgb.train(params, train, num_boost_round=rounds, callbacks=[log])
    assert model.current_iteration() == rounds
    model.save_model(str(dest/'fit.txt'))
    score = np.empty(data.end-N, 'f')
    for i in range(N, data.end, 90000):
        j = min(data.end, i+90000)
        score[i-N:j-N] = model.predict(data.features(i,j), raw_score=True, num_threads=THREADS)
    assert np.isfinite(score).all() and score.std() > .1
    np.save(dest/'margin.npy', score.reshape(RECEIVERS, r.T), allow_pickle=False)
    gains = dict(zip(data.names, model.feature_importance('gain').tolist()))
    files = {k:r.sha(dest/k) for k in ('margin.npy', 'fit.txt')}
    result = dict(protocol=ARMS[arm], arm=arm, tag=tag, columns=data.names, seed=seed, index=INDEX, matrix=MATRIX,
                  script=r.sha(Path(__file__)), rounds=rounds, observations=639648, cells=N, capacity=int(capacity),
                  program=os.environ['REL'], job=os.environ['PBS_JOBID'], library=lgb.__version__, subjects=RECEIVERS, proteins=r.T,
                  contrasts=comparisons, gain=gains, seconds=time.monotonic()-start, files=files)
    temp = dest/'card.json.partial'
    temp.write_text(json.dumps(result, sort_keys=True, indent=2)+'\n')
    temp.replace(record)
    print('ISSUED', arm, seed, files, result['seconds'])


if __name__ == '__main__':
    fit()
