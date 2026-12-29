"""Calibrate the exact protein interaction comparison against exposure- and missingness-matched controls."""

from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from pathlib import Path
import os, time, argparse, multiprocessing as mp
import numpy as np
from threadpoolctl import threadpool_limits
import subspace22 as s

b, t, a, v, c = s.b, s.t, s.a, s.v, s.c
ROOT = 'viewsA'
FULL = a.PROT
EXTRA = ('bio_dated', 'bio_physical', 'bio_placebo')
VARS = FULL + EXTRA
SEQ = FULL[:6]
CAT = FULL[6:]
FUNCTION = CAT[:3]
EMBED = CAT[3:]
NC = 12
KINDS = ('strict', 'binned')
FAMILIES = ('full', 'catalogue')
BLOCKS = {
    'full': FULL,
    'catalogue': CAT,
    'sequence': SEQ,
    'functional': FUNCTION,
    'regional': EMBED,
    'augmented': FULL + ('bio_physical', 'bio_dated'),
    'seq_functional': SEQ + FUNCTION,
    'seq_regional': SEQ + EMBED,
    'seq_physical': SEQ + ('bio_physical',),
    'seq_dated': SEQ + ('bio_dated',),
    'domain': ('bio_domain',),
    'molecular': ('bio_molecular',),
    'pathway': ('bio_pathway',),
    'physical': ('bio_physical',),
    'dated': ('bio_dated',),
    'whole': ('bio_whole',),
    'cavity': ('bio_cavity',),
    'placebo': ('bio_placebo',),
    'control': tuple('bio_placebo' if k == 'bio_cavity' else k for k in FULL),
}
FORECASTS = tuple(BLOCKS) + tuple(f'{group}_{kind}{draw}' for kind in KINDS for draw in range(NC) for group in FAMILIES)
STORE = (
    'functional',
    'regional',
    'sequence',
    'seq_functional',
    'seq_regional',
    'control',
    'seq_physical',
    'augmented',
    'physical',
    'dated',
    'cavity',
    'placebo',
)
STREAM = 17543869


def keymap(kind, degree, pos, available, linked):
    assert kind in KINDS and available.shape == (len(degree), 6) and np.all(degree > 0)
    assert np.all(pos >= 0) and np.all(pos <= degree)
    if kind == 'strict':
        left, right = degree, pos
    else:
        left = np.floor(np.log2(degree)).astype('i4')
        right = np.minimum(3, (4 * pos) // degree)
    return np.column_stack((left, right, available.astype('i4'), linked.astype('i4'))).astype('i4')


def maps(degree, pos, available, linked, kind, key):
    codes = keymap(kind, degree, pos, available, linked)
    cells = defaultdict(list)
    for j, k in enumerate(map(tuple, codes)):
        cells[k].append(j)
    base = np.arange(len(degree))
    mobile = np.array([len(cells[tuple(c)]) > 1 for c in codes])
    outputs = []
    for draw in range(NC):
        rng = np.random.default_rng([STREAM, *key, KINDS.index(kind), draw])
        order = base.copy()
        for group in cells.values():
            if len(group) > 1:
                at = rng.permutation(group)
                order[at] = np.roll(at, int(rng.integers(1, len(group))))
        np.testing.assert_array_equal(np.sort(order), base)
        np.testing.assert_array_equal(order != base, mobile)
        np.testing.assert_array_equal(codes[order], codes)
        if kind == 'strict':
            np.testing.assert_array_equal(degree[order], degree)
            np.testing.assert_array_equal(pos[order], pos)
        outputs.append(order)
    repeat = np.stack(outputs)
    assert repeat.shape == (NC, len(degree))
    return repeat


def reassigned(Z, order):
    assert Z.shape[1] % len(VARS) == 0
    blocks = Z.reshape(len(Z), len(VARS), -1)
    result = blocks[:, : len(FULL)].copy()
    result[:, len(SEQ) :] = blocks[order, len(SEQ) : len(FULL)]
    np.testing.assert_array_equal(result[:, : len(SEQ)], blocks[:, : len(SEQ)])
    return result.reshape(len(Z), -1) * (len(VARS) / len(FULL)) ** 0.5


def assess(z, p, active, order, degree, linked, kind, draw):
    catalogue = s.view(z, VARS, CAT)
    changed = np.any(catalogue != catalogue[order], axis=1)
    moved = order != np.arange(len(order))
    assert np.all(~changed | moved)
    # Top decile by receptor degree, retaining every tie at the boundary.
    heavy = degree >= np.quantile(degree, 0.90, method='higher')
    short = dict(
        kind=kind,
        draw=draw,
        proteins=len(order),
        linked=int(linked.sum()),
        moved=int(moved.sum()),
        changed=int(changed.sum()),
        exposure_shift=int(abs(degree - degree[order]).sum()),
    )
    for name, take in [
        ('all', np.ones(len(p), bool)),
        ('top', heavy[p]),
        ('mobile', active),
        ('mobile_top', heavy[p] & active),
    ]:
        short[name + '_rows'] = int(take.sum())
        short[name + '_moved'] = int(moved[p[take]].sum())
        short[name + '_changed'] = int(changed[p[take]].sum())
    return short


def fit(x, z, q, u, d, p, qd, qp, labels, active, linked, key):
    rows, R, card = s.contrast(d, p, active, True)
    degree = np.bincount(p)
    pos = np.bincount(p, weights=labels).astype('i8')
    available = np.linalg.norm(z.reshape(len(z), len(VARS), -1)[:, len(SEQ) : len(FULL)], axis=2) > 1.0e-12
    coverage = dict(
        proteins=len(degree), mapped=int(linked.sum()), rows=len(p), mobile=int(active.sum()), directions=R.shape[1]
    )
    for j, k in enumerate(CAT):
        coverage[k + '_count'] = int(available[:, j].sum())
        coverage[k + '_active'] = int(available[p[active], j].sum())
    state = {'kept': rows}
    scores = {}
    pins = {}
    shifts = []

    def one(name, ref, query):
        assert ref.shape[1] == query.shape[1]
        G = s.kernel(x, ref, d, p, rows, R, 1)
        alpha = s.solve_one(G, R, d, p, rows, labels[:, None], 1)
        vec = s.issue(x, ref, q, query, d, p, qd, qp, rows, alpha, 1)[:, 0]
        assert np.isfinite(vec).all()
        scores[name] = vec
        pins[name] = b.digest(alpha[:, 0])
        if name in STORE:
            state['coef_' + name] = alpha[:, 0]

    for name, block in BLOCKS.items():
        one(name, s.view(z, VARS, block), s.view(u, VARS, block))
    for kind in KINDS:
        orders = maps(degree, pos, available, linked, kind, key)
        state['orders_' + kind] = orders.astype('i4')
        coverage[kind + '_distinct'] = len(np.unique(orders, axis=0))
        for j, order in enumerate(orders):
            shifts.append(assess(z, p, active, order, degree, linked, kind, j))
            for name in FAMILIES:
                aligned = reassigned(z, order) if name == 'full' else s.view(z[order], VARS, CAT)
                baseline = s.view(u, VARS, BLOCKS[name])
                one(f'{name}_{kind}{j}', aligned, baseline)
    assert set(scores) == set(FORECASTS)
    return np.column_stack([scores[k] for k in FORECASTS]), state, pins, coverage, shifts


def worker(task):
    sd, cell = task
    start = time.monotonic()
    z = DATA[sd]
    i, j = b.cut(z['fold'], cell)
    b.disjoint(z, i, j)
    stem = f'{sd}_{cell:02d}'
    x = MODEL / 'fits' / (stem + '.json')
    y = MODEL / 'fits' / (stem + '.npz')
    forecast = TMP / (stem + '.npz')
    assert b.sha(x) == PRIOR['files'][stem]
    source = b.get(x)
    assert source['model'] == b.sha(y) and source['scratch'] == b.sha(forecast)
    previous = b.array(forecast)
    assert source['spec']['training'] == b.digest(i) and source['spec']['held'] == b.digest(j)
    labels = z['y'][i].astype('i4')
    assert not source['application_labels'] and source['spec']['outcomes'] == b.digest(labels)
    spec = dict(
        sd=sd,
        cell=cell,
        train=b.digest(i),
        held=b.digest(j),
        prior=b.sha(x),
        training_labels=b.digest(labels),
        design=SIGN,
    )
    model = OUT / 'fits' / (stem + '.npz')
    receipt = OUT / 'fits' / (stem + '.json')
    issued = SCRATCH / (stem + '.npz')
    if receipt.exists() and model.exists() and issued.exists():
        check = b.get(receipt)
        assert check['spec'] == spec and b.sha(model) == check['model'] and b.sha(issued) == check['issued']
        return b.sha(receipt)
    (dx, d), (dq, qd), (tx, p), (tq, qp) = v.partition(z, i, j)
    d, p, qd, qp = (h.ravel() for h in (d, p, qd, qp))
    rng = np.random.default_rng(sd * 713 + cell * 2141)
    first, q, da = a.axis_features(VIEWS, a.DRUG, dx, dq, rng)
    second, u, ta = a.axis_features(VIEWS, VARS, tx, tq, rng)
    active, _ = c.possible(d, p, labels)
    linked = VIEWS['linked'][tx].astype(bool)
    assert linked.shape == (len(tx),)
    with np.load(y, allow_pickle=False) as archive:
        np.testing.assert_array_equal(da, archive['drug'])
        np.testing.assert_array_equal(ta, archive['protein'])
        np.testing.assert_array_equal(np.flatnonzero(active), archive['rows'])
    result, state, digests, coverage, shifts = fit(
        first, second, q, u, d, p, qd, qp, labels, active, linked, (sd, cell)
    )
    np.testing.assert_array_equal(previous['query'], j)
    replay = previous['score'][:, [s.METHODS.index(k) for k in ('main', 'annotation')]]
    diff = float(np.max(abs(result[:, :2] - replay)))
    np.testing.assert_allclose(result[:, :2], replay, atol=1.0e-8, rtol=1.0e-8)
    result[:, :2] = replay
    assert result.shape == (len(j), len(FORECASTS))
    state.update(drug=da, protein=ta)
    signatures = {k: b.digest(v) for k, v in state.items()}
    if not model.exists():
        b.save(model, **state)
    previous = b.array(model)
    assert signatures == {k: b.digest(v) for k, v in previous.items()}
    b.save(issued, query=j, score=result)
    record = dict(
        spec=spec,
        state=signatures,
        coefficients=digests,
        coverage=coverage,
        shifts=shifts,
        score=b.digest(result),
        model=b.sha(model),
        bytes=model.stat().st_size,
        issued=b.sha(issued),
        held_outcomes=False,
        drift=diff,
    )
    if not receipt.exists():
        b.write(receipt, record)
    assert b.get(receipt) == record
    b.log(
        'Fitted',
        sd,
        cell,
        len(d),
        int(active.sum()),
        len(FORECASTS),
        model.stat().st_size,
        round(time.monotonic() - start, 3),
    )
    return b.sha(receipt)


def diagnostic():
    from tempfile import TemporaryDirectory

    rng = np.random.default_rng(155229)
    d, p = np.indices((8, 8))
    d, p = d.ravel(), p.ravel()
    y = ((d + p) % 2).astype('i4')
    active = c.possible(d, p, y)[0]
    true = np.ones(8, bool)
    features = dict(
        x=rng.normal(size=(8, len(a.DRUG) * 3)),
        z=rng.normal(size=(8, len(VARS) * 3)),
        q=rng.normal(size=(5, len(a.DRUG) * 3)),
        u=rng.normal(size=(4, len(VARS) * 3)),
    )
    left, right = np.indices((5, 4))
    left, right = left.ravel(), right.ravel()
    pred, state, signs, coverage, shifts = fit(
        **features, d=d, p=p, qd=left, qp=right, labels=y, active=active, linked=true, key=(71, 3)
    )
    assert pred.shape == (20, len(FORECASTS)) and len(shifts) == 24
    assert all(k['changed'] == 8 and k['exposure_shift'] == 0 for k in shifts)
    check = fit(**features, d=d, p=p, qd=left[:4], qp=right[:4], labels=y, active=active, linked=true, key=(71, 3))[0]
    np.testing.assert_allclose(pred[:4], check, atol=1.0e-8)
    degree = np.arange(1, 9)
    pattern = np.ones((8, 6), bool)
    for order in maps(degree, degree // 2, pattern, true, 'strict', (1, 2)):
        np.testing.assert_array_equal(order, np.arange(8))
    with TemporaryDirectory() as folder:
        one = Path(folder) / 'model.npz'
        two = Path(folder) / 'query.npz'
        state.update(drug=np.arange(8), protein=np.arange(8))
        b.save(one, **state)
        b.save(two, query=np.arange(20), score=pred)
        loaded = b.array(one)
        for key, arr in state.items():
            assert b.digest(loaded[key]) == b.digest(arr)
        assert b.digest(b.array(two)['score']) == b.digest(pred)
    print('Matched exposure, predictor, replay and save tests passed.', flush=True)


def run(tag, series, fit_pin, workers):
    global OUT, SCRATCH, MODEL, TMP, PRIOR, VIEWS, DATA, SIGN
    assert __debug__ and 'F5_REVIEW' not in os.environ and series.isalnum() and 1 <= workers <= b.THREADS
    MODEL, TMP = s.paths(tag, 'exactB')
    assert b.sha(MODEL / 'issued.json') == fit_pin
    PRIOR = b.get(MODEL / 'issued.json')
    assert not PRIOR['reviewed'] and PRIOR['cohort'] == tag and len(PRIOR['files']) == 96
    assert PRIOR['design'] == b.sha(MODEL / 'design.json')
    spec = b.get(MODEL / 'design.json')
    assert spec['code'] == b.sha(Path(s.__file__)) and spec['arms'] == list(s.METHODS)
    OUT, SCRATCH = s.paths(tag, series)
    (OUT / 'fits').mkdir(parents=True, exist_ok=True)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    VIEWS, sig = b.views(tag, a.DRUG + VARS + ('linked',))
    assert sig == a.AXES[tag]
    DATA = {sd: b.pack(tag, sd) for sd in b.SEEDS}
    doc = OUT / 'design.json'
    rec = dict(
        tag=tag,
        policy='development',
        code=b.sha(Path(__file__)),
        plan=b.sha(Path(__file__).with_name('MATCHED_VIEWS.md')),
        fit=fit_pin,
        forecasts=list(FORECASTS),
        blocks={k: list(v) for k, v in BLOCKS.items()},
        maps=NC,
        axes=sig,
    )
    if not doc.exists():
        b.write(doc, rec)
    assert b.get(doc) == rec
    SIGN = b.sha(doc)
    tasks = [(sd, tile) for sd in b.SEEDS for tile in range(16)]
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('fork')) as pool:
        done = list(pool.map(worker, tasks, chunksize=1))
    ledger = OUT / 'issued.json'
    summary = dict(
        cohort=tag,
        design=SIGN,
        files={f'{sd}_{cell:02d}': h for (sd, cell), h in zip(tasks, done, strict=True)},
        reviewed=False,
    )
    if not ledger.exists():
        b.write(ledger, summary)
    assert b.get(ledger) == summary
    b.log('Closed', tag, b.sha(ledger))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('tag', choices=list(a.AXES))
    ap.add_argument('--source')
    ap.add_argument('--series', default=ROOT)
    ap.add_argument('--workers', type=int, default=b.THREADS)
    ap.add_argument('--test', action='store_true')
    opt = ap.parse_args()
    with threadpool_limits(1):
        diagnostic()
        if not opt.test:
            run(opt.tag, opt.series, opt.source, opt.workers)
