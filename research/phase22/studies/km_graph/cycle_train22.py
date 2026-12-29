"""Separate the measured support from its signs in each strict double-cold rectangle."""

import argparse, os, time
from pathlib import Path
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from threadpoolctl import threadpool_limits
import bridge_train22 as t
import cycle_constraints22 as fixed
import test_cycle22 as test

b, v, c = t.b, t.v, t.v.c
PREVIOUS = {
    'bindingdb': '2aaed3f5ce68e9a15983f4f42ba655a9d2a00d6ef43650103457932bda2c9b8a',
    'biosnap': '0b679a1812a2631519664fbc110a7e621933253a879fc6bdfc40002ce0962018',
}
SCRIPTS = ('cycle_train22.py', 'cycle_constraints22.py', 'test_cycle22.py', 'CYCLE.md')
ARMS = (
    'aligned',
    'global',
    'ligand',
    'receptor',
    'constrained0',
    'constrained1',
    'constrained2',
    'maximal',
    'support',
    'residual',
    'complete',
)
LOSSES = ('binary', 'balanced')
SERIES = 'cycleA'
PRIOR = 'bridgeA'


def spec(tag):
    previous = t.ROOT / PRIOR / tag
    assert b.sha(previous / 'issued.json') == PREVIOUS[tag]
    record = b.get(previous / 'issued.json')
    assert not record['reviewed'] and record['design'] == b.sha(previous / 'design.json')
    original = b.get(previous / 'design.json')
    expected = t.metadata()
    assert all(original[name] == val for name, val in expected.items())
    return dict(
        tag=tag,
        code={k: b.sha(v.HERE / k) for k in SCRIPTS},
        reference=PREVIOUS[tag],
        reference_design=record['design'],
        arms=list(ARMS),
        objectives=list(LOSSES),
        seeds=list(fixed.SEEDS),
        models=96 * len(ARMS) * len(LOSSES) * len(t.STARTS),
    )


def geometry(z, views, bank, query, key):
    (d, di), (qd, iq), (p, ti), (qt, it) = v.partition(z, bank, query)
    y = z['y'][bank].astype('i4')
    ix = di.ravel()
    jx = ti.ravel()
    left = v.similarity(views, 'chemical', qd, d)[1]
    right = v.similarity(views, 'protein', qt, p)[1]
    experiments, card = fixed.assignments(ix, jx, y, key)

    def calculate(which):
        return v.geometry(left, right, ix[which], jx[which], iq.ravel(), it.ravel(), np.arange(int(which.sum())))

    def expand(labels):
        return v.design(np.stack([calculate(labels == k) for k in (0, 1)], axis=1), 'all')

    observed = {k: expand(values) for k, values in experiments.items()}
    total = calculate(np.ones(len(bank), bool))
    observed['support'] = v.design(np.stack([total, total], axis=1), 'all')
    x = observed['aligned']
    offset = x - observed['global']
    conditional = x - 0.5 * (observed['ligand'] + observed['receptor'])
    constrained = x - np.mean([observed['constrained' + str(j)] for j in range(3)], axis=0)
    observed['residual'] = np.column_stack((offset, conditional, constrained))
    observed['complete'] = np.column_stack((x, observed['support'], conditional, constrained))
    assert tuple(observed) == ARMS
    assert all(np.isfinite(m).all() and m.shape[0] == len(query) and m.dtype == np.float32 for m in observed.values())
    return observed, dict(
        **card,
        role=list(map(int, key)),
        fit=b.digest(bank),
        trial=b.digest(query),
        issued=len(query),
        signed=b.digest(y),
        interventions={k: b.digest(x) for k, x in experiments.items()},
    )


def inputs(z, views, sd, cell, training, held):
    fold = z['fold']
    inner = np.unique(fold[training])
    assert len(inner) == 9
    bank = {}
    present = np.zeros(len(training), 'i4')
    history = []
    for role in inner:
        left, right = b.cut(fold[training], int(role))
        source, query = training[left], training[right]
        b.disjoint(z, source, held)
        b.disjoint(z, query, held)
        b.disjoint(z, source, query)
        acquired, meta = geometry(z, views, source, query, (sd, cell, int(role)))
        for k, x in acquired.items():
            bank.setdefault(k, np.empty((len(training), x.shape[1]), 'f'))[right] = x
        present[right] += 1
        history.append(meta)
    assert np.all(present == 1) and all(np.isfinite(x).all() for x in bank.values())
    application, meta = geometry(z, views, training, held, (sd, cell, cell))
    history.append(meta)
    return bank, application, history


def worker(key):
    start = time.perf_counter()
    sd, cell = key
    z = DATA[sd]
    i, j = b.cut(z['fold'], cell)
    b.disjoint(z, i, j)
    stem = f'{sd}_{cell:02d}'
    folder = DIR / 'fits'
    record = folder / (stem + '.json')
    weights = folder / (stem + '_models.npz')
    forecast = folder / (stem + '.npz')
    prior = OLD / 'fits' / (stem + '.json')
    assert b.sha(prior) == ARCHIVE['jobs'][stem]
    before = b.get(prior)
    cfg = dict(
        sd=sd,
        cell=cell,
        train=b.digest(i),
        test=b.digest(j),
        training=b.digest(z['y'][i]),
        spec=SIGN,
        prior=b.sha(prior),
    )
    assert (
        before['cfg']['training'] == cfg['train']
        and before['cfg']['query'] == cfg['test']
        and before['cfg']['labels'] == cfg['training']
    )
    if record.exists():
        note = b.get(record)
        assert note['cfg'] == cfg and note['weights'] == b.sha(weights) and note['forecast'] == b.sha(forecast)
        return b.sha(record)
    x, w, cards = inputs(z, VIEW, sd, cell, i, j)
    for old, new in zip(before['support'], cards, strict=True):
        assert old['key'] == new['role'] and old['train'] == new['fit'] and old['apply'] == new['trial']
        assert old['train_labels'] == new['signed']
        assert old['positive'] == new['positive'] and old['rows'] == new['rows']
    for name in LOSSES:
        frozen = before['features']['relative__all__' + name]
        assert frozen['training'] == b.digest(x['aligned']) and frozen['receiving'] == b.digest(w['aligned'])
    b.log('Prepared', sd, cell, round(time.perf_counter() - start, 2))
    y = z['y'][i].astype('i4')
    criterion = t.loss.Loss(y, z['drug'][i], z['t'][i])
    assert criterion.counts == before['pair_counts']
    outputs = {}
    states = {}
    for arm in ARMS:
        for objective in LOSSES:
            name = arm + '__' + objective
            values, models = t.train(x[arm], w[arm], y, objective, criterion, name)
            outputs[name] = values
            states.update(models)
    earlier = prior.with_suffix('.npz')
    assert b.sha(earlier) == before['outputs']
    with np.load(earlier, allow_pickle=False) as old:
        for objective in LOSSES:
            np.testing.assert_array_equal(outputs['aligned__' + objective], old['relative__all__' + objective])
    b.save(weights, **states)
    b.save(forecast, train=i, test=j, **outputs)
    for path, source in [(weights, states), (forecast, outputs)]:
        with np.load(path, allow_pickle=False) as signed:
            for name, value in source.items():
                np.testing.assert_array_equal(value, signed[name])
    seconds = round(time.perf_counter() - start, 3)
    record0 = dict(
        cfg=cfg,
        sources=cards,
        columns={k: int(x[k].shape[1]) for k in x},
        reference=True,
        train={k: b.digest(x[k]) for k in x},
        test={k: b.digest(w[k]) for k in w},
        models=len(states),
        weights=b.sha(weights),
        forecast=b.sha(forecast),
        held_labels=False,
        bytes=weights.stat().st_size,
        seconds=seconds,
        job=os.environ.get('PBS_JOBID'),
    )
    b.write(record, record0)
    b.log('Closed', sd, cell, len(states), seconds)
    return b.sha(record)


def run(tag, workers):
    global VIEW, DATA, DIR, SIGN, OLD, ARCHIVE
    assert __debug__ and 'F5_REVIEW' not in os.environ and tag in v.AXES
    assert os.environ.get('CUDA_VISIBLE_DEVICES', '-1') == '-1' and 1 <= workers <= b.THREADS
    metadata = spec(tag)
    OLD = t.ROOT / PRIOR / tag
    ARCHIVE = b.get(OLD / 'issued.json')
    VIEW, stamp = b.views(tag, v.NAMES)
    assert stamp == v.AXES[tag]
    DATA = {sd: b.pack(tag, sd) for sd in b.SEEDS}
    DIR = t.ROOT / SERIES / tag
    (DIR / 'fits').mkdir(parents=True, exist_ok=True)
    doc = DIR / 'design.json'
    if not doc.exists():
        b.write(doc, metadata)
    assert b.get(doc) == metadata
    SIGN = b.sha(doc)
    jobs = [(sd, cell) for sd in b.SEEDS for cell in range(16)]
    b.log('Inputs verified', tag, stamp, SIGN, len(jobs), workers)
    # Run the LP self-test in an independent process before a parallel Linux fork.
    import subprocess, sys

    subprocess.run([sys.executable, '-B', str(Path(test.__file__))], check=True)
    with threadpool_limits(1), ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('fork')) as pool:
        fitted = list(pool.map(worker, jobs, chunksize=1))
    record = dict(
        design=SIGN,
        cohort=tag,
        rows=len(DATA[b.SEEDS[0]]['y']),
        jobs={f'{sd}_{cell:02d}': value for (sd, cell), value in zip(jobs, fitted, strict=True)},
        models=metadata['models'],
        partitions=len(jobs),
        reviewed=False,
    )
    dest = DIR / 'issued.json'
    if not dest.exists():
        b.write(dest, record)
    assert b.get(dest) == record
    b.log('Sealed', tag, len(jobs), metadata['models'], b.sha(dest))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('tag', choices=list(PREVIOUS))
    parser.add_argument('--workers', type=int, default=b.THREADS)
    options = parser.parse_args()
    run(options.tag, options.workers)
