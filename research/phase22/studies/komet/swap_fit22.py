"""Refit equal-capacity graph experts after constrained endpoint swaps."""

import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
import time
import numpy as np
import scipy
import path_train22 as z
import swap_fields22 as a

t, p, c, e, f, m = z.t, z.p, z.c, z.e, z.f, z.m
q = a.q
T, N, V = z.T, z.N, z.V
PREVIOUS = 'ae4cd511eafaf6ae97be389776def62f23382d26826a615226268e6dfb264a4f'
SCRIPTS = (
    *z.SCRIPTS,
    'cold_roles22.py',
    'SWAP.md',
    'swap_graph22.py',
    'swap_fields22.py',
    'swap_fit22.py',
    'test_swaps22.py',
)
TREATMENTS = ('graph_one', 'graph', 'walk', 'graph_walk', 'dual_walk')
ARMS = (
    TREATMENTS
    + tuple(f'swap{index}_{method}' for index in range(len(q.SEEDS)) for method in TREATMENTS)
    + ('clean', 'clean_swap')
)
FOLDERS = ('swap0', 'swap1', 'swap2', 'clean', 'clean_swap')


def prior(parent, history):
    _, base, edges = z.prior(parent)
    assert c.digest(history / 'receipt.json') == PREVIOUS
    card = c.read(history / 'receipt.json')
    assert card['design'] == c.digest(history / 'design.json') and card['topology'] == c.digest(
        history / 'topologies.json'
    )
    assert card['predictions'] == c.digest(history / 'scores.npz')
    methods = c.read(history / 'design.json')
    assert all(c.digest(c.HERE / k) == v for k, v in methods['source'].items())
    graphs = c.read(history / 'topologies.json')['roles']
    for k, (i, j) in enumerate(t.ROLES):
        for key in ['A', 'B', 'query', 'fit']:
            assert edges[k][key] == graphs[k][key]
        assert edges[k]['A'] == i and edges[k]['B'] == j
    return base['kernels'], edges, graphs, card


def signature():
    return dict(
        source={k: c.digest(c.HERE / k) for k in SCRIPTS},
        previous=PREVIOUS,
        origin=z.PREVIOUS,
        versions=dict(numpy=np.__version__, scipy=scipy.__version__, lightgbm=m.lgb.__version__),
        labels=T,
        withheld_labels=0,
        seeds=list(m.SEEDS),
        rounds=m.STEPS,
        options=m.SETTINGS,
        roles=25,
        methods=list(ARMS),
        connections=list(q.SEEDS),
        sweeps=list(q.MARKS),
        models=len(t.ROLES) * len(ARMS) * len(m.SEEDS),
    )


def filtered(packet, groups, rows, proof):
    drop = q.conflicts(packet, rows)
    entries = np.zeros(T, bool)
    entries[rows] = ~drop
    count = np.asarray([entries[groups[r['donor_A'], r['donor_B']][0]].sum() for r in proof])
    assert count.min() > 0 and count.sum() == entries.sum()
    return ~drop, count / count.sum()


def cell(packet, groups, geometry, reference, work, dest, digest, i, j):
    train, test, rows, target, weights, proof = t.f.context(packet, groups, i, j)
    base_1, base_2 = e.gathered(packet, groups, geometry, i, j, proof)
    u, v = f.gathered(packet, groups, reference, i, j, proof)
    choose, adjusted = filtered(packet, groups, rows, proof)
    assert len(rows) == len(base_1) == len(u) and len(base_2) == len(v) == len(weights) * len(target)
    issued, points = {}, {}

    def learn(tag, method, fit, apply, trimmed=False):
        use = choose if trimmed else np.ones(len(rows), bool)
        x = fit[use]
        active = rows[use]
        start = p.mode(method)
        labels = packet['y'][active]
        base = train['cautious'][use] if not trimmed else np.zeros(len(x))
        assert not trimmed or start == 'graph'
        offset = m.offset(base, start)
        w = adjusted if trimmed else weights
        spec = dict(
            design=digest,
            method=tag,
            cell=[i, j],
            width=x.shape[1],
            train=c.vector(x),
            apply=c.vector(apply),
            eligible=c.vector(active.astype('i4')),
            predicted=c.vector(target.astype('i4')),
            outcomes=c.vector(labels),
            offset=c.vector(offset),
            weights=c.vector(w),
        )

        def trainer(seed):
            return m.fit(x, labels, base, apply, start, seed)

        delta, points[tag] = t.record(dest / 'fits', f'{i}_{j}_{tag}', apply, spec, trainer)
        issued[tag] = p.pool(delta, method, test['cautious'], w, len(target))[method]

    for arm in TREATMENTS:
        learn(arm, arm, p.design(arm, train['support'], base_1, u), p.design(arm, test['support'], base_2, v))
    for j0 in range(len(q.SEEDS)):
        key = f'swap{j0}'
        direct, applied = e.gathered(packet, groups, work / key, i, j, proof)
        path, walk = f.gathered(packet, groups, work / key, i, j, proof)
        np.testing.assert_array_equal(u[..., :11], path[..., :11])
        np.testing.assert_array_equal(v[..., :11], walk[..., :11])
        for arm in TREATMENTS:
            method = {'walk': 'null_walk', 'graph_walk': 'graph_control', 'dual_walk': 'dual_control'}.get(arm, arm)
            a1, a2 = (base_1, base_2) if arm in ('graph_walk', 'dual_walk') else (direct, applied)
            learn(
                f'{key}_{arm}',
                method,
                p.design(method, train['support'], a1, path),
                p.design(method, test['support'], a2, walk),
            )
    for key in ('clean', 'clean_swap'):
        x, y = e.gathered(packet, groups, work / key, i, j, proof)
        learn(key, 'graph_one', p.direct(x, 'graph_one'), p.direct(y, 'graph_one'), True)
    assert set(issued) == set(ARMS)
    assert all(
        np.isfinite(x).all() and x.shape == (len(target),) and x.min() > 0 and x.max() < 1 for x in issued.values()
    )
    info = dict(
        receiver=[i, j],
        reference=proof,
        weights=weights.tolist(),
        clean_weights=adjusted.tolist(),
        eligible=len(rows),
        clean_rows=int(choose.sum()),
        clean=c.vector(rows[choose].astype('i4')),
        models=points,
        query=c.vector(target.astype('i4')),
        outputs={k: c.vector(x) for k, x in issued.items()},
    )
    return target - T, issued, info


def setup(base, hist, geometry, reference, work, dest, design, headers, existing, stage):
    global data
    assert __debug__ and 'F5_REVIEW' not in os.environ
    packet = e.source.packet(base, hist)
    if stage == 'edges':
        data = (
            packet,
            e.source.load(geometry, 'chemical'),
            e.source.load(geometry, 'protein'),
            geometry,
            reference,
            work,
            headers,
            existing,
        )
    else:
        assert stage == 'models'
        data = (packet, t.f.partitions(packet), geometry, reference, work, dest, design)


def fields(role):
    start = time.monotonic()
    i, j = role
    packet, x, y, geometry, ref, work, headers, existing = data
    left, right = headers[0][i * 5 + j], headers[1][i * 5 + j]
    if not existing:
        assert e.role(packet, x, y, geometry, i, j) == left
        assert f.histories(packet, x, y, ref, i, j, left) == right
    item = a.simulate(packet, x, y, work, role, dict(edges=left['values'], paths=right['values']), geometry, ref)
    print('Verified exchange', role, round(time.monotonic() - start, 3), flush=True)
    return item


def estimates(role):
    start = time.monotonic()
    result = cell(*data, *role)
    print('Verified paired estimators', role, len(result[1]), round(time.monotonic() - start, 3), flush=True)
    return result


def run(base, hist, origin, parent, geometry, ref, work, dest, workers):
    assert __debug__ and 'F5_REVIEW' not in os.environ and os.environ.get('CUDA_VISIBLE_DEVICES', '-1') == '-1'
    assert 1 <= workers <= int(os.environ.get('THREADS', '1'))
    assert work != dest and all(not k.is_relative_to(c.HERE) for k in (work, dest))
    for folder in (work, dest, dest / 'fits', *(work / k for k in FOLDERS)):
        folder.mkdir(exist_ok=True, parents=True)
    kernels, edges, walks, historical = prior(origin, parent)
    existing = (
        geometry is not None
        and ref is not None
        and all(
            (geometry / f'edges_{i}_{j}.npy').exists() and (ref / f'paths_{i}_{j}.npy').exists() for i, j in t.ROLES
        )
    )
    if not existing:
        geometry = work
        ref = work
        proof = e.source.merged(base, work)
    else:
        proof = {k: c.vector(e.source.load(geometry, k)) for k in kernels}
    assert proof == kernels
    design = signature()
    t.snapshot(dest / 'design.json', dict(**design, kernels=proof))
    pin = c.digest(dest / 'design.json')
    for task, worker in [('edges', fields), ('models', estimates)]:
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context('spawn'),
            initializer=setup,
            initargs=(base, hist, geometry, ref, work, dest, pin, (edges, walks), existing, task),
        ) as pool:
            values = list(pool.map(worker, t.ROLES, chunksize=1))
        if task == 'edges':
            assert len(values) == 25
            t.snapshot(dest / 'roles.json', dict(design=pin, roles=values))
    seen = np.zeros(N + V, 'i4')
    out = {k: np.full(len(seen), np.nan) for k in ARMS}
    cells = {}
    for (i, j), (rows, scores, record) in zip(t.ROLES, values, strict=True):
        key = f'{i}_{j}'
        actual = historical['cells'][key]
        for label in ('receiver', 'reference', 'query', 'weights'):
            assert actual[label] == record[label]
        for arm in TREATMENTS:
            assert record['outputs'][arm] == actual['outputs'][arm]
        seen[rows] += 1
        for k, v in scores.items():
            out[k][rows] = v
        cells[key] = record
    assert np.all(seen == 1) and all(np.isfinite(v).all() for v in out.values())
    with np.load(parent / 'scores.npz', allow_pickle=False) as zed:
        for arm in TREATMENTS:
            np.testing.assert_array_equal(zed[arm], out[arm])
    raw = dest / 'scores.npz'
    if not raw.exists():
        c.save(raw, out)
    with np.load(raw, allow_pickle=False) as save:
        assert set(save.files) == set(out)
        for k, v in out.items():
            np.testing.assert_array_equal(save[k], v)
    receipt = dict(
        design=pin,
        roles=c.digest(dest / 'roles.json'),
        predictions=c.digest(raw),
        cells=cells,
        models=design['models'],
        vectors={k: c.vector(v) for k, v in out.items()},
    )
    t.snapshot(dest / 'receipt.json', receipt)
    print('Closed', receipt['models'], 'models and', len(out), 'scores', c.digest(dest / 'receipt.json'), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for key in ('base', 'forecasts', 'origin', 'previous', 'work', 'output'):
        parser.add_argument('--' + key, required=True, type=Path)
    for key in ('geometry', 'reference'):
        parser.add_argument('--' + key, type=Path)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    run(
        args.base.resolve(),
        args.forecasts.resolve(),
        args.origin.resolve(),
        args.previous.resolve(),
        args.geometry.resolve() if args.geometry else None,
        args.reference.resolve() if args.reference else None,
        args.work.resolve(),
        args.output.resolve(),
        args.workers,
    )
