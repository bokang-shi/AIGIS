"""Fit and replay paired density calibration, writing an atomic receipt per cell and treatment."""

from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
import time

import numpy as np

import degree_model22 as m
import degree_context22 as f

e, c = m.e, m.c
T, V, N = f.T, f.V, f.N
ROLES = tuple((i, j) for i in range(5) for j in range(5))
SCRIPTS = (
    'DEGREE.md',
    'degree_prepare22.py',
    'degree_sources22.py',
    'degree_context22.py',
    'degree_edges22.py',
    'degree_model22.py',
    'degree_train22.py',
    'test_degree22.py',
    'km_sources22.py',
)


def settings():
    return dict(
        source={k: c.digest(c.HERE / k) for k in SCRIPTS},
        marginals=e.source.IMPORT,
        geometry=c.MATERIAL,
        versions=dict(numpy=np.__version__, lightgbm=m.lgb.__version__),
        models=list(m.ARMS),
        settings=m.SETTINGS,
        seeds=list(m.SEEDS),
        steps=m.STEPS,
        receiving_cells=25,
        contexts=16,
        pools=list(m.POOLS),
        powers=[list(p) for p in e.POWERS],
        scope=list(e.SCOPES),
        fields=list(e.FIELDS),
        classes=list(e.CLASSES),
        chemical=list(e.source.cweights),
        protein=list(e.source.pweights),
        seed=e.SEED,
        training=T,
        validation_outcomes=0,
        assessment_outcomes=0,
    )


def snapshot(dest, data):
    if not dest.exists():
        c.save(dest, data)
    assert c.read(dest) == data, dest.name


def record(dest, tag, z, request, trainer):
    raw = dest / (tag + '.npz')
    pin = dest / (tag + '.json')
    if not pin.exists():
        payload = {}
        values = []
        for k, seed in enumerate(m.SEEDS):
            update, payload['model_' + str(k)] = trainer(seed)
            values.append(update)
        payload['margins'] = np.stack(values)
        c.save(raw, payload)
        with np.load(raw, allow_pickle=False) as bank:
            for key, v in payload.items():
                np.testing.assert_array_equal(v, bank[key])
        c.save(pin, dict(spec=request, sha256=c.digest(raw), vectors={k: c.vector(v) for k, v in payload.items()}))
    card = c.read(pin)
    assert card['spec'] == request and card['sha256'] == c.digest(raw)
    with np.load(raw, allow_pickle=False) as bank:
        assert card['vectors'] == {k: c.vector(bank[k]) for k in bank.files}
        delta = bank['margins']
        assert delta.shape == (len(m.SEEDS), len(z))
        for k in range(len(m.SEEDS)):
            m.reload(bank['model_' + str(k)], z, delta[k])
    return delta, dict(archive=card['sha256'], receipt=c.digest(pin), fields=z.shape[1], models=len(m.SEEDS))


def cell(p, groups, work, dest, design, i, j):
    train, test, rows, q, w, proof = f.context(p, groups, i, j)
    a, b = e.gathered(p, groups, work, i, j, proof)
    assert len(a) == len(rows) and len(b) == len(q) * len(w)
    point = {}
    values = {}
    for method in m.ARMS:
        x = m.fields(train['support'], a, method)
        z = m.fields(test['support'], b, method)
        request = dict(
            design=design,
            method=method,
            receiver=[i, j],
            train=c.vector(x),
            apply=c.vector(z),
            fit=c.vector(rows.astype('i4')),
            test=c.vector(q.astype('i4')),
            width=x.shape[1],
            outcome=c.vector(p['y'][rows]),
            offset=c.vector(m.offset(train['cautious'], method)),
        )
        assert x.shape[1] == z.shape[1] and np.isfinite(x).all() and np.isfinite(z).all()

        def trainer(seed):
            return m.fit(x, p['y'][rows], train['cautious'], z, method, seed)

        tag = f'{i}_{j}_{method}'
        delta, point[method] = record(dest / 'fits', tag, z, request, trainer)
        values.update(m.marginalize(delta, method, test['cautious'], w, len(q)))
    values['consensus'] = np.mean([values[k] for k in ('reference', 'dual', 'proper')], axis=0)
    assert set(values) == set(m.ARMS + m.POOLS)
    for k, v in values.items():
        assert v.shape == (len(q),) and np.isfinite(v).all() and v.min() > 0 and v.max() < 1
    receipt = dict(
        receiver=[i, j],
        reference=proof,
        weights=w.tolist(),
        models=point,
        query=c.vector(q.astype('i4')),
        outputs={k: c.vector(v) for k, v in values.items()},
    )
    return q - T, values, receipt


def worker_setup(base, hist, work, dest, design, task):
    global context
    assert __debug__ and 'F5_REVIEW' not in os.environ
    p = e.source.packet(base, hist)
    if task == 'edges':
        context = (p, e.source.load(work, 'chemical'), e.source.load(work, 'protein'), work)
    else:
        assert task == 'models'
        context = (p, f.partitions(p), work, dest, design)


def make_edges(role):
    start = time.monotonic()
    at = e.role(*context, *role)
    print('Checked reference', role, at['predicted'], round(time.monotonic() - start, 2), flush=True)
    return at


def make_models(role):
    start = time.monotonic()
    item = cell(*context, *role)
    print('Checked models', role, len(item[1]), round(time.monotonic() - start, 2), flush=True)
    return item


def run(base, hist, work, dest, workers):
    assert __debug__ and 'F5_REVIEW' not in os.environ and os.environ.get('CUDA_VISIBLE_DEVICES', '-1') == '-1'
    assert 1 <= workers <= int(os.environ.get('THREADS', '1'))
    assert not dest.is_relative_to(c.HERE) and not work.is_relative_to(c.HERE)
    assert work != dest and not dest.is_relative_to(work) and not work.is_relative_to(dest)
    dest.mkdir(exist_ok=True, parents=True)
    work.mkdir(exist_ok=True, parents=True)
    (dest / 'fits').mkdir(exist_ok=True)
    proof = e.source.merged(base, work)
    snapshot(dest / 'design.json', dict(**settings(), kernels=proof))
    sig = c.digest(dest / 'design.json')
    for task, func in [('edges', make_edges), ('models', make_models)]:
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context('spawn'),
            initializer=worker_setup,
            initargs=(base, hist, work, dest, sig, task),
        ) as pool:
            members = list(pool.map(func, ROLES, chunksize=1))
        if task == 'edges':
            assert sum(detail['predicted'] for detail in members) == 8 * c.SIZE
            assert sum(detail['peak_checks'] for detail in members) == 32 * c.SIZE
            snapshot(dest / 'roles.json', dict(design=sig, membership=members))
    predictions = {k: np.full(V + N, np.nan) for k in m.ARMS + m.POOLS}
    counts = np.zeros(V + N, 'i4')
    proof = {}
    for idx, ((i, j), (q, values, record)) in enumerate(zip(ROLES, members, strict=True)):
        assert record['receiver'] == [i, j] and len(record['reference']) == 16
        counts[q] += 1
        for key, val in values.items():
            assert np.isnan(predictions[key][q]).all()
            predictions[key][q] = val
        proof[f'{i}_{j}'] = record
    assert (counts == 1).all() and len(proof) == 25
    archive = dest / 'result.npz'
    if not archive.exists():
        c.save(archive, predictions)
    with np.load(archive, allow_pickle=False) as z:
        assert set(z.files) == set(predictions)
        for k, v in predictions.items():
            np.testing.assert_array_equal(z[k], v)
    card = dict(
        design=sig,
        roles=c.digest(dest / 'roles.json'),
        predictions=c.digest(archive),
        models=25 * len(m.ARMS) * len(m.SEEDS),
        vectors={k: c.vector(v) for k, v in predictions.items()},
        cells=proof,
    )
    snapshot(dest / 'receipt.json', card)
    print(
        'Sealed',
        card['models'],
        'estimators',
        len(predictions),
        'forecasts',
        c.digest(dest / 'receipt.json'),
        flush=True,
    )


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--forecasts', type=Path, required=True)
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--workers', type=int, default=1)
    args = p.parse_args()
    run(args.base.resolve(), args.forecasts.resolve(), args.work.resolve(), args.output.resolve(), args.workers)
