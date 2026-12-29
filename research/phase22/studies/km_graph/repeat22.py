"""F5 graph mechanism follow-up. Refit the projected sketch under repeated historical controls."""

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse, os, time, multiprocessing as mp
import numpy as np
from scipy.linalg import solve
from threadpoolctl import threadpool_limits
import additive22 as a
import cycle_constraints22 as c
import cycle_train22 as bridge

f = bridge.fixed
b, t, v = a.b, a.t, a.v
GLOBAL = 96
STRICT = 24
NAMES = (
    ('observed', 'previous_shuffle', 'maximum')
    + tuple('global' + str(i) for i in range(GLOBAL))
    + tuple('vertex' + str(i) for i in range(STRICT))
)
WIDTH = a.PAIR_WIDTH
DESIGN = 'repeatA'


def proposals(d, p, y, key, proof):
    can, card = c.possible(d, p, y)
    assert card['eligible'] == proof['eligible'] and card['rows'] == proof['rows'] and card['frozen'] == proof['frozen']
    address = d.astype('i8') * int(p.max() + 1) + p
    _, ix, count = np.unique(address, return_inverse=True, return_counts=True)
    fixed = count[ix.ravel()] > 1
    values = []
    movement = []
    for rep in range(GLOBAL):
        rng = np.random.default_rng([356231, rep, *key])
        choice = c.subset_shuffle(y, ~fixed, None, rng)
        values.append(choice)
        movement.append(int(np.sum(choice != y)))
    y0 = c.sums(d, p, y)
    optima = []
    for rep in range(STRICT):
        seed = c.SEEDS[rep] if rep < len(c.SEEDS) else 2703721 + 2987 * rep
        rng = np.random.default_rng([seed, *key])
        choice = c.optimise(d, p, y, can, rng)
        if rep < len(c.SEEDS):
            assert b.digest(choice) == proof['interventions']['constrained' + str(rep)]
        optima.append(choice)
    maximum = c.optimise(d, p, y, can, np.random.default_rng([313637, *key]), True)
    assert b.digest(maximum) == proof['interventions']['maximal']
    highest = int(np.sum(maximum != y))
    for choice in [*optima, maximum]:
        for x, z in zip(c.sums(d, p, choice), y0, strict=True):
            np.testing.assert_array_equal(x, z)
        assert np.array_equal(y[~can], choice[~can]) and np.sum(choice != y) <= highest
    moved = [int(np.sum(cand != y)) for cand in optima]
    active = np.vstack([cand != y for cand in optima])
    values = np.column_stack((y, y, maximum, *values, *optima))
    assert (
        values.shape == (len(y), len(NAMES)) and np.isin(values, [0, 1]).all() and np.all(values.sum(0) == int(y.sum()))
    )
    assert np.array_equal(values[fixed], np.repeat(y[fixed, None], len(NAMES), axis=1))
    card.update(
        maximum=highest,
        global_changes=movement,
        strict_changes=moved,
        strict_any=int(active.any(0).sum()),
        strict_always=int(active.all(0).sum()),
        distinct=len(np.unique(active, axis=0)),
    )
    return values, card


def issue(x, z, d, p, q, qp, labels, model):
    k = a.Orthogonal(d, p)
    residual = k.project(labels)
    draws = []
    checks = []
    for idx, seed in enumerate(a.RANDOM):
        rng = np.random.default_rng(seed)
        left = rng.standard_normal((x.shape[1], a.PAIR_WIDTH))
        right = rng.standard_normal((z.shape[1], a.PAIR_WIDTH))
        training = (x @ left)[d] * (z @ right)[p] / a.PAIR_WIDTH**0.5
        testing = (q @ left) * (qp @ right) / a.PAIR_WIDTH**0.5
        regressors = k.project(training)
        residual[:, 1] = k.project(rng.permutation(labels[:, 0].astype('d')))
        gram = regressors.T @ regressors
        gram.flat[:: len(gram) + 1] += 1.0
        weights = solve(gram, regressors.T @ residual, assume_a='pos')
        original = model['pair' + str(idx) + '_exact']
        np.testing.assert_allclose(weights[:, :2], original, rtol=2.0e-8, atol=5.0e-8)
        draws.append(testing @ weights)
        checks.append(b.digest(weights))
    return np.mean(draws, axis=0), checks


def worker(pair):
    sd, cell = pair
    start = time.monotonic()
    z = DATA[sd]
    i, j = b.cut(z['fold'], cell)
    b.disjoint(z, i, j)
    key = (sd, cell, cell)
    stem = f'{sd}_{cell:02d}'
    src = ADD / 'fits' / stem
    old = CYCLE / 'fits' / stem
    assert b.sha(src.with_suffix('.json')) == ADD_PIN['slots'][stem]
    assert b.sha(old.with_suffix('.json')) == CYCLE_PIN['jobs'][stem]
    source = b.get(src.with_suffix('.json'))
    prior = b.get(old.with_suffix('.json'))
    assert source['cfg']['fit'] == prior['cfg']['train'] == b.digest(i)
    assert source['cfg']['test'] == prior['cfg']['test'] == b.digest(j)
    assert b.sha(src.with_suffix('.npz')) == source['predictions']
    model = b.array(src.with_suffix('.npz'))
    y = z['y'][i].astype('i4')
    previous = prior['sources'][-1]
    assert previous['role'] == list(key) and previous['signed'] == b.digest(y)
    receipt = OUT / 'fits' / (stem + '.json')
    forecast = SCRATCH / (stem + '.npz')
    config = dict(
        sd=sd,
        cell=cell,
        train=b.digest(i),
        held=b.digest(j),
        source=ADD_PIN['slots'][stem],
        bridge=CYCLE_PIN['jobs'][stem],
        design=SIGN,
    )
    if receipt.exists() and forecast.exists():
        note = b.get(receipt)
        assert note['spec'] == config and note['issued'] == b.sha(forecast)
        return b.sha(receipt)
    (dx, d), (dx0, dq), (tx, p), (tx0, pq) = v.partition(z, i, j)
    d, dq, p, pq = (x.ravel() for x in (d, dq, p, pq))
    signs, card = proposals(d, p, y, key, previous)
    rng = np.random.default_rng(source['cfg']['seed'])
    left, lq, da = a.axis_features(VIEWS, a.DRUG, dx, dx0, rng)
    right, rq, ta = a.axis_features(VIEWS, a.PROT, tx, tx0, rng)
    np.testing.assert_array_equal(model['drug'], da)
    np.testing.assert_array_equal(model['protein'], ta)
    measured, digests = issue(left, right, d, p, lq[dq], rq[pq], signs, model)
    assert np.isfinite(measured).all()
    expected = model['values'][:, [-2, -1]]
    np.testing.assert_allclose(measured[:, :2], expected, rtol=2.0e-8, atol=5.0e-8)
    # Carry forward the original first two vectors exactly for subsequent contrasts.
    max_drift = float(np.max(abs(measured[:, :2] - expected)))
    measured[:, :2] = expected
    b.save(forecast, query=j, score=measured)
    note = dict(
        spec=config,
        eligible=card,
        labels=b.digest(signs),
        replay=max_drift,
        weights=digests,
        issued=b.sha(forecast),
        predicted=b.digest(measured),
        application_labels=False,
    )
    if receipt.exists():
        assert b.get(receipt) == note
    else:
        b.write(receipt, note)
    b.log('Fitted', sd, cell, card['rows'], card['maximum'], round(time.monotonic() - start, 3))
    return b.sha(receipt)


def paths(tag, series):
    return t.ROOT / series / tag, Path(os.environ['XX_SCR']) / 'km_graph' / series / tag


def run(tag, series, add_pin, signed, workers):
    global ADD, ADD_PIN, CYCLE, CYCLE_PIN, SIGN, OUT, VIEWS, SCRATCH, DATA
    assert __debug__ and 'F5_REVIEW' not in os.environ and series.isalnum() and 1 <= workers <= b.THREADS
    OUT, SCRATCH = paths(tag, series)
    (OUT / 'fits').mkdir(parents=True, exist_ok=True)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    ADD = t.ROOT / 'additiveA' / tag
    CYCLE = t.ROOT / bridge.SERIES / tag
    assert b.sha(ADD / 'issued.json') == add_pin and b.sha(CYCLE / 'issued.json') == signed
    ADD_PIN = b.get(ADD / 'issued.json')
    CYCLE_PIN = b.get(CYCLE / 'issued.json')
    assert not ADD_PIN['reviewed'] and not CYCLE_PIN['reviewed']
    assert b.sha(ADD / 'design.json') == ADD_PIN['design'] and b.get(ADD / 'design.json') == a.config(tag)
    assert b.sha(CYCLE / 'design.json') == CYCLE_PIN['design'] and b.get(CYCLE / 'design.json') == bridge.spec(tag)
    VIEWS, stamp = b.views(tag, a.DRUG + a.PROT)
    assert stamp == a.AXES[tag]
    DATA = {sd: b.pack(tag, sd) for sd in b.SEEDS}
    doc = OUT / 'design.json'
    spec = dict(
        tag=tag,
        code=b.sha(Path(__file__)),
        protocol=b.sha(Path(__file__).with_name('REPETITIONS.md')),
        prior=add_pin,
        controls=signed,
        names=list(NAMES),
        landmarks=stamp,
        global_controls=GLOBAL,
        vertex_controls=STRICT,
    )
    if not doc.exists():
        b.write(doc, spec)
    assert b.get(doc) == spec
    SIGN = b.sha(doc)
    tasks = [(sd, cell) for sd in b.SEEDS for cell in range(16)]
    b.log('Ready', tag, len(tasks), len(NAMES))
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('fork')) as pool:
        runs = list(pool.map(worker, tasks, chunksize=1))
    signatures = {f'{sd}_{cell:02d}': digest for (sd, cell), digest in zip(tasks, runs, strict=True)}
    record = dict(tag=tag, design=SIGN, files=signatures, reviewed=False, workers=workers)
    receipt = OUT / 'issued.json'
    if not receipt.exists():
        b.write(receipt, record)
    assert b.get(receipt) == record
    b.log('Closed', tag, b.sha(receipt))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('tag', choices=list(a.AXES))
    p.add_argument('--output', default=DESIGN)
    p.add_argument('--source', required=True)
    p.add_argument('--cycle', required=True)
    p.add_argument('--workers', type=int, default=b.THREADS)
    options = p.parse_args()
    with threadpool_limits(1):
        run(options.tag, options.output, options.source, options.cycle, options.workers)
