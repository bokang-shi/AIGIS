"""Crossed cold and density-matched graph learner. Only training labels enter this stage."""

import argparse
import time
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import scipy
import numpy as np
import path_train22 as p
import cold_graph22 as u
from cold_graph22 import r

c, m, t = p.c, p.m, p.t
SCRIPTS = (*p.SCRIPTS, 'COLD.md', 'cold_graph22.py', 'cold_fit22.py', 'cold_roles22.py', 'test_cold22.py')
ARMS = tuple(f'{stage}_{arm}' for stage in r.SETTINGS for arm in u.ARMS)
KERNELS = dict(
    chemical='1ad79ad0df8aac31f140b2bf4fbca1a407af174ff2e53ff08cafc0fdd1abad21',
    protein='1c09da027bd13a25b25685bb192dca37d9294fcbe6a0a7af2021bec3fa67d68e',
)


def signature(packet):
    return dict(
        source={k: c.digest(c.HERE / k) for k in SCRIPTS},
        inputs=c.MATERIAL,
        assignments=r.a.IMPORT,
        vectors={k: c.vector(v) for k, v in packet.items()},
        kernels=KERNELS,
        settings=m.SETTINGS,
        versions=dict(numpy=np.__version__, scipy=scipy.__version__, lightgbm=m.lgb.__version__),
        seeds=list(m.SEEDS),
        steps=m.STEPS,
        methods=list(ARMS),
        widths=u.WIDTH,
        omission=r.SALT,
        density=r.RETAIN_SEED,
        rewire=r.PERMUTE_SEED,
        references=len(r.ROLES),
        cells=len(r.CELLS),
        targets=2,
        contexts=64,
        labels=r.T,
        withheld_labels=0,
        number_models=len(r.CELLS) * len(ARMS) * len(m.SEEDS),
    )


def run_cell(packet, groups, work, dest, design, roles, cell):
    train, apply, rows, q, w = u.gathered(packet, groups, work, cell, roles)
    i, j, h = cell
    points, issued = {}, {}
    target = dest / 'fits'
    anchors = np.zeros(len(rows))
    zeros = np.zeros(len(apply))
    labels = packet['y'][rows]
    assert np.isfinite(anchors).all() and set(np.unique(labels)) == {0, 1}
    np.testing.assert_allclose(w.sum(), 1, atol=1e-12)
    for k, scope in enumerate(r.SETTINGS):
        for arm in u.ARMS:
            method = f'{scope}_{arm}'
            x = u.features(train[:, :, k], arm)
            z = u.features(apply[:, :, k], arm)
            assert np.isfinite(x).all() and np.isfinite(z).all()
            spec = dict(
                design=design,
                method=method,
                cell=list(cell),
                width=x.shape[1],
                train=c.vector(x),
                apply=c.vector(z),
                eligible=c.vector(rows.astype('i4')),
                predicted=c.vector(q.astype('i4')),
                outcomes=c.vector(labels),
            )

            def trainer(seed):
                return m.fit(x, labels, anchors, z, 'graph', seed)

            delta, points[method] = t.record(target, f'{i}_{j}_{h}_{method}', z, spec, trainer)
            issued[method] = m.marginalize(delta, 'graph', zeros, w, len(q))['graph']
    assert set(issued) == set(ARMS)
    for key, v in issued.items():
        assert np.isfinite(v).all() and v.shape == (len(q),) and 0 < v.min() <= v.max() < 1, key
    # Identical per-receptor/per-class bank sizes imply byte-identical receptor densities.
    np.testing.assert_array_equal(issued['cold_receptor'], issued['warm_receptor'])
    info = dict(
        receiver=list(cell),
        eligible=c.vector(rows.astype('i4')),
        examples=len(rows),
        targets=len(q),
        query=c.vector(q.astype('i4')),
        weights=w.tolist(),
        models=points,
        outputs={k: c.vector(v) for k, v in issued.items()},
    )
    return q - r.T, issued, info


def setup(base, history, geometry, work, dest, design, headers, task):
    global data
    assert __debug__ and 'F5_REVIEW' not in os.environ
    packet = u.material(base, history)
    if task == 'references':
        data = (packet, r.a.load(geometry, 'chemical'), r.a.load(geometry, 'protein'), work)
    else:
        assert task == 'models' and len(headers) == len(r.ROLES)
        data = (packet, r.groups(packet), work, dest, design, dict(zip(r.ROLES, headers, strict=True)))


def reference(role):
    start = time.monotonic()
    result = u.analyze(*data, role)
    print('Verified support', role, round(time.monotonic() - start, 3), flush=True)
    return result


def models(cell):
    start = time.monotonic()
    result = run_cell(*data, cell)
    print('Verified paired estimators', cell, len(result[1]), round(time.monotonic() - start, 3), flush=True)
    return result


def run(base, history, geometry, work, dest, workers):
    assert __debug__ and 'F5_REVIEW' not in os.environ and os.environ.get('CUDA_VISIBLE_DEVICES', '-1') == '-1'
    assert 1 <= workers <= int(os.environ.get('THREADS', '1'))
    assert work != dest and all(not k.is_relative_to(c.HERE) for k in (work, dest))
    for folder in (work, dest, dest / 'fits'):
        folder.mkdir(exist_ok=True, parents=True)
    if geometry is None or not all((geometry / (k + '.npy')).exists() for k in KERNELS):
        geometry = work
        proof = r.a.merged(base, geometry)
    else:
        proof = {k: c.vector(r.a.load(geometry, k)) for k in KERNELS}
    assert proof == KERNELS
    packet = u.material(base, history)
    sig = signature(packet)
    t.snapshot(dest / 'design.json', sig)
    design = c.digest(dest / 'design.json')
    headers = None
    for task, func, jobs in [('references', reference, r.ROLES), ('models', models, r.CELLS)]:
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context('spawn'),
            initializer=setup,
            initargs=(base, history, geometry, work, dest, design, headers, task),
        ) as pool:
            finished = list(pool.map(func, jobs, chunksize=1))
        if task == 'references':
            headers = finished
            assert len(headers) == 250
            t.snapshot(dest / 'roles.json', dict(design=design, roles=headers))
    counts = np.zeros(r.V + r.N, 'i4')
    out = {k: np.full(len(counts), np.nan) for k in ARMS}
    cases = {}
    for cell, (q, scores, record) in zip(r.CELLS, finished, strict=True):
        assert record['receiver'] == list(cell)
        counts[q] += 1
        for k, v in scores.items():
            out[k][q] = v
        cases['_'.join(map(str, cell))] = record
    assert (counts == 1).all() and all(np.isfinite(v).all() for v in out.values())
    raw = dest / 'scores.npz'
    if not raw.exists():
        c.save(raw, out)
    with np.load(raw, allow_pickle=False) as z:
        assert set(z.files) == set(out)
        for k, v in out.items():
            np.testing.assert_array_equal(z[k], v)
    report = dict(
        design=design,
        roles=c.digest(dest / 'roles.json'),
        predictions=c.digest(raw),
        vectors={k: c.vector(v) for k, v in out.items()},
        cells=cases,
        models=sig['number_models'],
    )
    t.snapshot(dest / 'receipt.json', report)
    print('Closed', report['models'], 'models and', len(out), 'scores', c.digest(dest / 'receipt.json'), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for key in ('base', 'forecasts', 'work', 'output'):
        parser.add_argument('--' + key, required=True, type=Path)
    parser.add_argument('--geometry', type=Path)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    run(
        args.base.resolve(),
        args.forecasts.resolve(),
        args.geometry.resolve() if args.geometry else None,
        args.work.resolve(),
        args.output.resolve(),
        args.workers,
    )
