"""Alternate training-only graph experts on the exact prior 25 receptor omissions."""

import argparse
import time
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import scipy
import numpy as np

import degree_train22 as t
import path_fields22 as f
import path_model22 as p

c, m, e = t.c, t.m, t.e
T, V, N = t.T, t.V, t.N
SCRIPTS = (*t.SCRIPTS, 'PATHS.md', 'path_fields22.py', 'path_model22.py', 'path_train22.py', 'test_paths22.py')
PREVIOUS = '97c42ddb82af9dda857f318386fa192ec09615927c7857e3fc06920a0eec4022'


def prior(home):
    assert c.digest(home / 'receipt.json') == PREVIOUS
    pack = c.read(home / 'receipt.json')
    assert pack['design'] == c.digest(home / 'design.json') and pack['roles'] == c.digest(home / 'roles.json')
    assert pack['predictions'] == c.digest(home / 'result.npz')
    definitions = c.read(home / 'design.json')
    assert all(c.digest(c.HERE / k) == v for k, v in definitions['source'].items())
    members = c.read(home / 'roles.json')['membership']
    assert len(members) == 25
    return pack, definitions, members


def signature():
    return dict(
        source={k: c.digest(c.HERE / k) for k in SCRIPTS},
        previous=PREVIOUS,
        versions=dict(numpy=np.__version__, scipy=scipy.__version__, lightgbm=m.lgb.__version__),
        settings=m.SETTINGS,
        seeds=list(m.SEEDS),
        steps=m.STEPS,
        methods=list(p.ARMS),
        pools=list(p.POOLS),
        widths=p.WIDTH,
        paths=list(f.FIELDS),
        scales=list(f.POWERS),
        roles=25,
        contexts=16,
        labels=T,
        withheld_labels=0,
        number_models=25 * len(m.SEEDS) * len(p.ARMS),
    )


def cell(packet, groups, geometry, work, dest, design, i, j):
    train, test, rows, q, w, proof = t.f.context(packet, groups, i, j)
    a, b = e.gathered(packet, groups, geometry, i, j, proof)
    u, v = f.gathered(packet, groups, work, i, j, proof)
    assert len(a) == len(u) == len(rows) and len(b) == len(v) == len(w) * len(q)
    points = {}
    issued = {}
    target = dest / 'fits'
    for method in p.ARMS:
        start = p.mode(method)
        x = p.design(method, train['support'], a, u)
        z = p.design(method, test['support'], b, v)
        assert x.shape[1] == z.shape[1] and np.isfinite(x).all() and np.isfinite(z).all()
        anchor = m.offset(train['cautious'], start)
        spec = dict(
            design=design,
            method=method,
            cell=[i, j],
            width=x.shape[1],
            train=c.vector(x),
            apply=c.vector(z),
            eligible=c.vector(rows.astype('i4')),
            predicted=c.vector(q.astype('i4')),
            outcomes=c.vector(packet['y'][rows]),
            offset=c.vector(anchor),
        )

        def trainer(seed):
            return m.fit(x, packet['y'][rows], train['cautious'], z, start, seed)

        delta, points[method] = t.record(target, f'{i}_{j}_{method}', z, spec, trainer)
        issued.update(p.pool(delta, method, test['cautious'], w, len(q)))
    issued['graph_blend'] = np.mean([issued[k] for k in ('graph', 'walk', 'graph_walk')], axis=0)
    issued['dual_consensus'] = np.mean([issued[k] for k in ('dual', 'dual_walk', 'dual_probability')], axis=0)
    assert set(issued) == set(p.ARMS + p.POOLS)
    assert all(np.isfinite(v).all() and v.shape == (len(q),) and v.min() > 0 and v.max() < 1 for v in issued.values())
    info = dict(
        receiver=[i, j],
        reference=proof,
        weights=w.tolist(),
        models=points,
        query=c.vector(q.astype('i4')),
        outputs={k: c.vector(v) for k, v in issued.items()},
    )
    return q - T, issued, info


def setup(base, hist, geometry, work, dest, design, headers, regenerate, task):
    global data
    assert __debug__ and 'F5_REVIEW' not in os.environ
    packet = e.source.packet(base, hist)
    if task == 'histories':
        data = (
            packet,
            e.source.load(geometry, 'chemical'),
            e.source.load(geometry, 'protein'),
            geometry,
            work,
            headers,
            regenerate,
        )
    else:
        assert task == 'models'
        data = (packet, t.f.partitions(packet), geometry, work, dest, design)


def histories(role):
    started = time.monotonic()
    i, j = role
    packet, chem, prot, geometry, work, headers, regenerate = data
    item = headers[i * 5 + j]
    if regenerate:
        reconstructed = e.role(packet, chem, prot, geometry, i, j)
        assert reconstructed == item
    assert c.vector(e.values(geometry, i, j)) == item['values']
    rec = f.histories(packet, chem, prot, work, i, j, item)
    print('Verified graph', role, round(time.monotonic() - started, 3), flush=True)
    return rec


def models(role):
    started = time.monotonic()
    record = cell(*data, *role)
    print('Verified estimators', role, len(record[1]), round(time.monotonic() - started, 3), flush=True)
    return record


def run(base, hist, parent, geometry, work, dest, workers):
    assert __debug__ and 'F5_REVIEW' not in os.environ and os.environ.get('CUDA_VISIBLE_DEVICES', '-1') == '-1'
    assert 1 <= workers <= int(os.environ.get('THREADS', '1'))
    assert work != dest and all(not k.is_relative_to(c.HERE) for k in (work, dest))
    for folder in (work, dest, dest / 'fits'):
        folder.mkdir(exist_ok=True, parents=True)
    origin, prior_design, headers = prior(parent)
    rebuild = geometry is None or not all((geometry / f'edges_{i}_{j}.npy').exists() for i, j in t.ROLES)
    if rebuild:
        geometry = work
        proof = e.source.merged(base, geometry)
    else:
        proof = {k: c.vector(e.source.load(geometry, k)) for k in ('chemical', 'protein')}
    assert proof == prior_design['kernels']
    t.snapshot(dest / 'design.json', dict(**signature(), kernels=proof))
    digest = c.digest(dest / 'design.json')
    for task, func in [('histories', histories), ('models', models)]:
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context('spawn'),
            initializer=setup,
            initargs=(base, hist, geometry, work, dest, digest, headers, rebuild, task),
        ) as pool:
            finished = list(pool.map(func, t.ROLES, chunksize=1))
        if task == 'histories':
            assert len(finished) == 25
            t.snapshot(dest / 'topologies.json', dict(design=digest, roles=finished))
    counts = np.zeros(N + V, 'i4')
    out = {k: np.full(N + V, np.nan) for k in p.ARMS + p.POOLS}
    cases = {}
    for (i, j), (q, scores, record) in zip(t.ROLES, finished, strict=True):
        name = f'{i}_{j}'
        fixed = origin['cells'][name]
        assert record['receiver'] == [i, j] and record['reference'] == fixed['reference']
        assert record['query'] == fixed['query'] and record['weights'] == fixed['weights']
        counts[q] += 1
        for k, v in scores.items():
            out[k][q] = v
        cases[name] = record
    assert (counts == 1).all() and all(np.isfinite(v).all() for v in out.values())
    with np.load(parent / 'result.npz', allow_pickle=False) as z:
        for key in ('graph', 'dual'):
            np.testing.assert_array_equal(out[key], z[key])
    packet = e.source.packet(base, hist)
    receptors = packet['t'][T:]
    for protein in np.unique(receptors):
        values = out['receptor'][receptors == protein]
        assert np.ptp(values) == 0
    raw = dest / 'scores.npz'
    if not raw.exists():
        c.save(raw, out)
    with np.load(raw, allow_pickle=False) as z:
        for k, v in out.items():
            np.testing.assert_array_equal(z[k], v)
    report = dict(
        design=digest,
        topology=c.digest(dest / 'topologies.json'),
        predictions=c.digest(raw),
        vectors={k: c.vector(v) for k, v in out.items()},
        cells=cases,
        models=signature()['number_models'],
    )
    t.snapshot(dest / 'receipt.json', report)
    print('Closed', report['models'], 'models and', len(out), 'scores', c.digest(dest / 'receipt.json'), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for key in ('base', 'forecasts', 'previous', 'work', 'output'):
        parser.add_argument('--' + key, required=True, type=Path)
    parser.add_argument('--geometry', type=Path)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    run(
        args.base.resolve(),
        args.forecasts.resolve(),
        args.previous.resolve(),
        args.geometry.resolve() if args.geometry else None,
        args.work.resolve(),
        args.output.resolve(),
        args.workers,
    )
