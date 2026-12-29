"""Strict training-only graph transfer. One independent checkpoint per held rectangle."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import time, os, sys
import multiprocessing as mp
import numpy as np
import scipy
import lightgbm as lgb
from threadpoolctl import threadpool_limits
import bridge_views22 as v
import bridge_loss22 as loss
import test_bridge22 as test

sys.path.insert(0, str(Path(os.environ.get('CROSSED_CODE', v.HERE.parent / 'crossed')).resolve()))
import base20 as b

b.SCR = Path(os.environ['XX_SCR']) / 'crossed'
HOME = Path(os.environ['XXII'])
ROOT = HOME / 'results/km_graph'
CODES = ('bridge_views22.py', 'bridge_loss22.py', 'bridge_train22.py', 'test_bridge22.py', 'TRANSFER.md')
BASES = ('base20.py', 'reference19.py', 'cluster19.py', 'coldmetric.py', 'manifest.json', 'score20.py')
F5_CODE = (
    'swap_graph22.py',
    'path_fields22.py',
    'degree_edges22.py',
    'cold_roles22.py',
    'degree_sources22.py',
    'degree_prepare22.py',
    'km_sources22.py',
)
STARTS = (51283, 193327)
STEPS = 96
SETTINGS = dict(
    objective='binary',
    metric='None',
    boost_from_average=False,
    num_threads=1,
    deterministic=True,
    force_col_wise=True,
    verbosity=-1,
    num_leaves=12,
    max_depth=6,
    min_data_in_leaf=60,
    learning_rate=0.04,
    lambda_l1=0.01,
    lambda_l2=6.0,
    feature_fraction=0.8,
    bagging_fraction=0.88,
    bagging_freq=1,
    max_bin=95,
    device_type='cpu',
)
POLICIES = {
    'binary': v.VARIANTS,
    'balanced': ('all', 'direct', 'swapped', 'late_null', 'positive', 'negative'),
    'drug': ('all', 'swapped'),
    'protein': ('all', 'swapped'),
}
SEEN = tuple((source, arm, name) for source in v.PACKS for name, methods in POLICIES.items() for arm in methods)


def metadata():
    return dict(
        code={k: b.sha(v.HERE / k) for k in CODES},
        base={k: b.sha(b.ROOT / k) for k in BASES},
        geometry={k: b.sha(v.c.HERE / k) for k in F5_CODE},
        starts=list(STARTS),
        steps=STEPS,
        options=SETTINGS,
        plans=[list(entry) for entry in SEEN],
        source=list(v.PACKS),
        columns=v.WIDTH,
        scale={k: list(x) for k, x in loss.SETTINGS.items()},
        transfer=v.AXES,
        versions=dict(numpy=np.__version__, scipy=scipy.__version__, lightgbm=lgb.__version__),
    )


def train(X, Z, y, objective, criterion, key):
    output = []
    states = {}
    for seed in STARTS:
        settings = dict(**SETTINGS, seed=seed)
        if objective != 'binary':
            settings.update(objective=criterion.objective(objective), bagging_fraction=1.0, bagging_freq=0)
        booster = lgb.train(settings, lgb.Dataset(X, label=y), num_boost_round=STEPS)
        steps = booster.current_iteration()
        assert 0 < steps <= STEPS
        raw = booster.predict(Z, raw_score=True, num_threads=1)
        assert np.isfinite(raw).all() and raw.shape == (len(Z),)
        txt = booster.model_to_string()
        verify = lgb.Booster(model_str=txt)
        np.testing.assert_array_equal(raw, verify.predict(Z, raw_score=True, num_threads=1))
        states[key + '__' + str(seed)] = np.frombuffer(txt.encode(), dtype='u1')
        output.append(raw)
    return np.stack(output), states


def inputs(z, views, sd, cell, train, test_rows):
    fold = z['fold']
    nested = np.unique(fold[train])
    assert len(nested) == 9 and cell not in nested
    out = np.full((len(train), 2, 2, 58), np.nan, 'f')
    visits = np.zeros(len(train), 'i4')
    records = []
    for role in nested:
        foundation, trials = b.cut(fold[train], int(role))
        bank = train[foundation]
        local = train[trials]
        b.disjoint(z, bank, local)
        b.disjoint(z, bank, test_rows)
        b.disjoint(z, local, test_rows)
        values, stamp = v.context(z, views, bank, local, (sd, cell, int(role)))
        out[trials] = values
        visits[trials] += 1
        records.append(stamp)
    assert np.all(visits == 1) and np.isfinite(out).all()
    # The tenth reference is the entire outer training rectangle.
    held, stamp = v.context(z, views, train, test_rows, (sd, cell, cell))
    records.append(stamp)
    return out, held, records


def exact(scores, ids):
    order = np.argsort(ids, kind='stable')
    assert np.all(np.diff(scores[:, order], axis=1)[:, np.diff(ids[order]) == 0] == 0)


def work(item):
    sd, cell = item
    z = DATA[sd]
    start = time.perf_counter()
    i, j = b.cut(z['fold'], cell)
    b.disjoint(z, i, j)
    machine = f'{sd}_{cell:02d}'
    folder = DIR / 'fits'
    rec = folder / (machine + '.json')
    output = folder / (machine + '.npz')
    weights = folder / (machine + '_models.npz')
    cfg = dict(
        assignment=sd, cell=cell, training=b.digest(i), query=b.digest(j), labels=b.digest(z['y'][i]), design=SIGN
    )
    if rec.exists():
        note = b.get(rec)
        assert note['cfg'] == cfg and note['outputs'] == b.sha(output) and note['weights'] == b.sha(weights)
        return b.sha(rec)
    design, trial, records = inputs(z, VIEW, sd, cell, i, j)
    elapsed = time.perf_counter() - start
    b.log('Available', sd, cell, len(i), len(j), round(elapsed, 2))
    y = z['y'][i].astype('i4')
    criterion = loss.Loss(y, z['drug'][i], z['t'][i])
    results = {}
    stored = {}
    fields = {}
    for source, method, objective in SEEN:
        key = f'{source}__{method}__{objective}'
        h = v.PACKS.index(source)
        X = v.design(design[:, h], method)
        Z = v.design(trial[:, h], method)
        assert len(X) == len(i) and len(Z) == len(j)
        score, states = train(X, Z, y, objective, criterion, key)
        if method == 'chemical':
            exact(score, z['drug'][j])
        if method == 'protein':
            exact(score, z['t'][j])
        fields[key] = dict(count=X.shape[1], training=b.digest(X), receiving=b.digest(Z))
        results[key] = score
        stored.update(states)
    assert len(results) == len(SEEN) and len(stored) == len(SEEN) * len(STARTS)
    b.save(output, train=i, query=j, **results)
    b.save(weights, **stored)
    with np.load(weights, allow_pickle=False) as saved:
        assert set(saved.files) == set(stored)
        for key, values in stored.items():
            np.testing.assert_array_equal(values, saved[key])
    with np.load(output, allow_pickle=False) as saved:
        assert len(saved.files) == 2 + len(SEEN)
        np.testing.assert_array_equal(saved['train'], i)
        np.testing.assert_array_equal(saved['query'], j)
        for key, values in results.items():
            np.testing.assert_array_equal(values, saved[key])
    elapsed = time.perf_counter() - start
    b.write(
        rec,
        dict(
            cfg=cfg,
            support=records,
            features=fields,
            pair_counts=criterion.counts,
            weights=b.sha(weights),
            outputs=b.sha(output),
            models=len(stored),
            seconds=elapsed,
            bytes=weights.stat().st_size,
            held_labels=False,
            job=os.environ.get('PBS_JOBID'),
        ),
    )
    b.log('Closed', sd, cell, len(stored), round(elapsed, 2))
    return b.sha(rec)


def run(tag, series, workers):
    global VIEW, DATA, DIR, SIGN
    assert __debug__ and 'F5_REVIEW' not in os.environ and tag in v.AXES and series.isalnum()
    assert os.environ.get('CUDA_VISIBLE_DEVICES', '-1') == '-1' and 1 <= workers <= b.THREADS
    test.test_gradient()
    test.test_support()
    VIEW, pin = b.views(tag, v.NAMES)
    assert pin == v.AXES[tag]
    DATA = {sd: b.pack(tag, sd) for sd in b.SEEDS}
    n = 14928 if tag == 'bindingdb' else 9766
    assert all(len(entry['y']) == n for entry in DATA.values())
    DIR = ROOT / series / tag
    (DIR / 'fits').mkdir(parents=True, exist_ok=True)
    doc = DIR / 'design.json'
    spec = dict(**metadata(), cohort=tag, methods=len(SEEN), models=96 * len(SEEN) * len(STARTS), partitions=b.SEEDS)
    if not doc.exists():
        b.write(doc, spec)
    assert b.get(doc) == spec
    SIGN = b.sha(doc)
    jobs = [(sd, cell) for sd in b.SEEDS for cell in range(16)]
    b.log('Inputs verified', tag, pin, SIGN, len(jobs), workers)
    with threadpool_limits(1), ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('fork')) as pool:
        fitted = list(pool.map(work, jobs, chunksize=1))
    record = dict(
        design=SIGN,
        cohort=tag,
        rows=n,
        jobs={f'{sd}_{cell:02d}': value for (sd, cell), value in zip(jobs, fitted, strict=True)},
        models=spec['models'],
        partitions=len(jobs),
        reviewed=False,
    )
    closed = DIR / 'issued.json'
    if not closed.exists():
        b.write(closed, record)
    assert b.get(closed) == record
    b.log('Sealed', tag, len(jobs), spec['models'], b.sha(closed))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('tag', choices=tuple(v.AXES))
    ap.add_argument('series')
    ap.add_argument('--workers', type=int, default=b.THREADS)
    args = ap.parse_args()
    run(args.tag, args.series, args.workers)
