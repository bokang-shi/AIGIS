"""Matched-budget variance controls for the catalogue projection. Fit on earlier endpoints only."""

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse, time, os, multiprocessing as mp
from types import SimpleNamespace
import numpy as np
from scipy.linalg import eigh, solve
from scipy.sparse import coo_matrix
from threadpoolctl import threadpool_limits
import rotation22 as r

m, s, b, a, v, c = r.m, r.s, r.b, r.a, r.v, r.c
SEED = 50771251
AXES = 18
REG = 4.0
FORMS = ('original', 'projected', 'rotated', 'sequence', 'joined')
HEADS = ('cycle', 'surface', 'additive')
FIXED = ('original', 'projected')
FORECASTS = tuple(f'{head}_{arm}_fixed' for arm in FIXED for head in HEADS) + tuple(
    f'{head}_{arm}_{j}' for j in range(r.DRAWS) for arm in FORMS for head in HEADS
)


def coordinates(x, q):
    mu = x.mean(0)
    x = x - mu
    k = min(AXES, x.shape[1])
    val, T = eigh(x.T @ x, subset_by_index=[x.shape[1] - k, x.shape[1] - 1], driver='evr')
    scale = max(1e-12, float(val.sum() / len(x))) ** 0.5
    return x @ T / scale, (q - mu) @ T / scale


def setup(d, p, y):
    assert set(np.unique(y)) == {0, 1}
    w = np.full(len(y), 0.5, dtype='d')
    groups = []
    for ids in (d, p):
        count = np.bincount(ids)
        positive = np.bincount(ids, weights=y).astype('i8')
        negative = count - positive
        mixed = (positive > 0) & (negative > 0)
        g = np.flatnonzero(mixed)
        assert len(g) > 0
        weight = 0.25 * len(y) / len(g)
        pn = np.where(y > 0, positive[ids], negative[ids])
        w += weight * mixed[ids] / pn
        index = np.cumsum(mixed) - 1

        def collect(sign):
            chosen = np.flatnonzero(mixed[ids] & (y == sign))
            mat = coo_matrix((1.0 / pn[chosen], (index[ids[chosen]], chosen)), shape=(len(g), len(y))).tocsr()
            np.testing.assert_allclose(np.asarray(mat.sum(1)), 1.0, atol=1e-8)
            return mat

        groups.append((weight, collect(1), collect(0)))
    return w, groups


def normal(X, y, setup):
    w, groups = setup
    G = X.T @ (X * w[:, None])
    rhs = X.T @ (w * y)
    for weight, u, v in groups:
        pos = u @ X
        neg = v @ X
        C = weight * (pos.T @ neg)
        G -= C + C.T
        rhs -= weight * neg.sum(0)
    # The first coordinate is an intercept.
    G.flat[:: len(G) + 1] += REG
    G[0, 0] -= REG
    assert abs(G[0, 0] - 0.5 * len(y)) < 1e-6
    return G, rhs


def combine(x, z, d, p):
    joint = (x[d, :, None] * z[p, None, :]).reshape(len(d), -1)
    return np.column_stack((np.ones(len(d)), x[d], z[p], joint))


def surface(X, T, d, p, qd, qp, y, setup):
    D, Q = X
    P, U = T
    train = combine(D, P, d, p)
    apply = combine(Q, U, qd, qp)
    G, rhs = normal(train, y, setup)
    size = 1 + D.shape[1] + P.shape[1]
    both = solve(G, rhs, assume_a='pos')
    one = solve(G[:size, :size], rhs[:size], assume_a='pos')
    np.testing.assert_allclose(G @ both, rhs, atol=1e-7)
    return (apply @ both, apply[:, :size] @ one), (both, one)


def projection(A, C, available, degree, pos, linked):
    group = r.basis(A, C, available, degree, pos, linked, 'conditional')
    fixed = C.copy()
    for ids, M, U, E in group:
        fixed[ids] -= U @ E
        assert np.max(np.abs(M.T @ (C[ids] - fixed[ids]))) < 1e-8
    delta = C - fixed
    assert np.max(abs(A.T @ delta)) < 1e-8
    assert np.max(abs(np.column_stack((degree, pos)).T @ delta)) < 1e-6
    assert np.max(abs(fixed.T @ delta)) < 1e-8
    return group, fixed


def bootstrap(views, dx, dq, key, j):
    rng = np.random.default_rng([SEED, *key, j])
    # Draw 64 landmark slots with replacement from the distinct eligible molecules.
    wrapper = SimpleNamespace(choice=lambda universe, n, replace: rng.choice(universe, n, replace=True))
    X, Q, ids = a.axis_features(views, a.DRUG, dx, dq, wrapper)
    assert set(ids) <= set(dx) and not np.intersect1d(ids, dq).size
    return X, Q, ids


def fit(x, q, z, u, d, p, qd, qp, y, active, linked, key, boots):
    rows, R, _ = s.contrast(d, p, active, True)
    degree = np.bincount(p)
    pos = np.bincount(p, weights=y).astype('i8')
    weights = np.bincount(p[active], minlength=len(degree))
    avail = np.linalg.norm(z.reshape(len(z), len(m.VARS), -1)[:, len(m.SEQ) : len(m.FULL)], axis=2) > 1e-12
    A = s.view(z, m.VARS, m.SEQ)
    C = s.view(z, m.VARS, m.CAT)
    Qa = s.view(u, m.VARS, m.SEQ)
    Qc = s.view(u, m.VARS, m.CAT)
    group, F = projection(A, C, avail, degree, pos, linked)
    rot = []
    for j in range(r.DRAWS):
        L, J = r.rotate(C, group, np.random.default_rng([r.SEED, *key, 2, j]))
        theta = np.pi / 2
        V = C + ((np.cos(theta) - 1) * L + np.sin(theta) * J)
        assert np.max(abs(V.T @ V - C.T @ C)) < 1e-8
        assert np.max(abs(A.T @ (V - C))) < 1e-8
        rot.append(V)
    treatment = dict(
        original=(C, Qc),
        projected=(F, Qc),
        sequence=(A, Qa),
        joined=(np.column_stack((A, C)) / np.sqrt(2), np.column_stack((Qa, Qc)) / np.sqrt(2)),
    )
    proto = {k: coordinates(*pair) for k, pair in treatment.items()}
    losses = setup(d, p, y)
    scores = {}
    pins = {}
    state = {}

    def run(X, Q, j, arms):
        chemical = coordinates(X, Q)
        for arm in arms:
            if arm == 'rotated':
                V, T = rot[j], Qc
                receptor = coordinates(V, T)
            else:
                V, T = treatment[arm]
                receptor = proto[arm]
            G = s.kernel(X, V, d, p, rows, R, 1)
            coef = s.solve_one(G, R, d, p, rows, y[:, None], 1)
            cycle = s.issue(X, V, Q, T, d, p, qd, qp, rows, coef, 1)[:, 0]
            outcome, params = surface(chemical, receptor, d, p, qd, qp, y, losses)
            for head, value, fit in zip(HEADS, (cycle, *outcome), (coef[:, 0], *params), strict=True):
                name = f'{head}_{arm}_{j}'
                assert np.isfinite(value).all()
                scores[name] = value
                pins[name] = b.digest(fit)
                if arm == 'projected' and j == 'fixed':
                    state[head] = fit

    run(x, q, 'fixed', FIXED)
    anchors = []
    unique = []
    for j, (X, Q, ids) in enumerate(boots):
        anchors.append(ids)
        unique.append(len(np.unique(ids)))
        run(X, Q, j, FORMS)
    assert set(scores) == set(FORECASTS)
    state['boot_ids'] = np.stack(anchors)
    assert len(state['boot_ids']) == r.DRAWS
    diag = dict(
        active=int(active.sum()),
        directions=R.shape[1],
        source_molecules=len(x),
        source_receptors=len(z),
        boot_min=min(unique),
        boot_max=max(unique),
        boot_mean=float(np.mean(unique)),
        residual=r.energy(C - F, weights),
        energy=r.energy(C, weights),
        conditional_rank=sum(U.shape[1] for _, _, U, _ in group),
    )
    return np.column_stack([scores[k] for k in FORECASTS]), state, pins, diag


def worker(task):
    sd, cell = task
    start = time.monotonic()
    z = DATA[sd]
    i, j = b.cut(z['fold'], cell)
    b.disjoint(z, i, j)
    stem = f'{sd}_{cell:02d}'
    past = MODEL / 'fits' / (stem + '.json')
    score = TMP / (stem + '.npz')
    assert b.sha(past) == PRIOR['files'][stem]
    first = b.get(past)
    assert first['issued'] == b.sha(score) and not first['held_outcomes']
    y = z['y'][i].astype('i4')
    ref = first['spec']
    assert ref['train'] == b.digest(i) and ref['held'] == b.digest(j)
    assert ref['training_labels'] == b.digest(y) and ref['design'] == PRIOR['design']
    spec = dict(
        sd=sd,
        cell=cell,
        train=b.digest(i),
        held=b.digest(j),
        prior=b.sha(past),
        training_labels=b.digest(y),
        design=SIGN,
    )
    receipt = OUT / 'fits' / (stem + '.json')
    model = receipt.with_suffix('.npz')
    issued = SCRATCH / (stem + '.npz')
    if receipt.exists() and issued.exists() and model.exists():
        check = b.get(receipt)
        assert check['spec'] == spec and b.sha(issued) == check['issued'] and b.sha(model) == check['model']
        return b.sha(receipt)
    (dx, d), (dq, qd), (tx, p), (tq, qp) = v.partition(z, i, j)
    d, p, qd, qp = (h.ravel() for h in (d, p, qd, qp))
    rng = np.random.default_rng(sd * 713 + cell * 2141)
    x, q, da = a.axis_features(VIEWS, a.DRUG, dx, dq, rng)
    second, u, ta = a.axis_features(VIEWS, m.VARS, tx, tq, rng)
    active, _ = c.possible(d, p, y)
    linked = VIEWS['linked'][tx].astype(bool)
    old = BASE / 'fits' / (stem + '.json')
    assert b.sha(old) == ref['prior'] and b.get(old)['model'] == b.sha(old.with_suffix('.npz'))
    with np.load(old.with_suffix('.npz'), allow_pickle=False) as archive:
        np.testing.assert_array_equal(da, archive['drug'])
        np.testing.assert_array_equal(ta, archive['protein'])
        np.testing.assert_array_equal(np.flatnonzero(active), archive['kept'])
    key = (sd, cell)
    boots = [bootstrap(VIEWS, dx, dq, key, k) for k in range(r.DRAWS)]
    result, state, pins, diag = fit(x, q, second, u, d, p, qd, qp, y, active, linked, key, boots)
    assert result.shape == (len(j), len(FORECASTS))
    previous = b.array(score)
    np.testing.assert_array_equal(previous['query'], j)
    stamp = previous['score'][:, r.FORECASTS.index('catalogue')]
    index = FORECASTS.index('cycle_original_fixed')
    diff = float(np.max(abs(result[:, index] - stamp)))
    np.testing.assert_allclose(result[:, index], stamp, atol=1e-8, rtol=1e-8)
    result[:, index] = stamp
    state.update(drug=da, protein=ta, kept=np.flatnonzero(active))
    sig = {k: b.digest(w) for k, w in state.items()}
    if not model.exists():
        b.save(model, **state)
    assert sig == {k: b.digest(w) for k, w in b.array(model).items()}
    b.save(issued, query=j, score=result)
    record = dict(
        spec=spec,
        coefficients=pins,
        state=sig,
        diagnostic=diag,
        score=b.digest(result),
        issued=b.sha(issued),
        model=b.sha(model),
        size=model.stat().st_size,
        held_outcomes=False,
        drift=diff,
    )
    if not receipt.exists():
        b.write(receipt, record)
    assert b.get(receipt) == record
    b.log('Fitted', sd, cell, len(d), int(active.sum()), len(FORECASTS), round(time.monotonic() - start, 3))
    return b.sha(receipt)


def diagnostic():
    from tempfile import TemporaryDirectory

    rng = np.random.default_rng(4159)
    d, p = np.indices((8, 14))
    d, p = d.ravel(), p.ravel()
    y = ((d + p) % 2).astype('i4')
    active = c.possible(d, p, y)[0]
    X = np.column_stack((np.ones(len(d)), rng.normal(size=(len(d), 7))))
    G, rhs = normal(X, y, setup(d, p, y))
    ref = 0.5 * (X.T @ X)
    h = 0.5 * (X.T @ y)
    ref.flat[:: len(ref) + 1] += REG
    ref[0, 0] -= REG
    for ids in [d, p]:
        for index in np.unique(ids):
            a1 = X[(ids == index) & (y == 1)]
            z1 = X[(ids == index) & (y == 0)]
            T = (a1[:, None] - z1[None]).reshape(-1, X.shape[1])
            weight = 0.25 * len(d) / (len(np.unique(ids)) * len(T))
            ref += weight * (T.T @ T)
            h += weight * T.sum(0)
    np.testing.assert_allclose(G, ref, atol=1e-9)
    np.testing.assert_allclose(rhs, h, atol=1e-9)
    x = rng.normal(size=(8, 10))
    q = rng.normal(size=(4, 10))
    z = rng.normal(size=(14, len(m.VARS)))
    u = rng.normal(size=(3, len(m.VARS)))
    left, right = np.indices((4, 3))
    left, right = left.ravel(), right.ravel()
    boots = [(rng.normal(size=x.shape), rng.normal(size=q.shape), np.arange(len(x))) for _ in range(r.DRAWS)]

    def one(sl):
        return fit(x, q, z, u, d, p, left[sl], right[sl], y, active, np.ones(len(z), bool), (10, 4), boots)

    pred, state, pins, diag = one(slice(None))
    assert pred.shape == (12, len(FORECASTS)) and len(pins) == 126
    small = one([6, 1, 6])[0]
    np.testing.assert_allclose(pred[[6, 1, 6]], small, atol=1e-8)
    np.testing.assert_allclose(pred[[3]], one([3])[0], atol=1e-8)
    with TemporaryDirectory() as dest:
        path = Path(dest) / 'result.npz'
        b.save(path, **state)
        assert set(state) == set(b.array(path))
        for k, arr in b.array(path).items():
            np.testing.assert_array_equal(arr, state[k])
    print(
        'Verified explicit pair loss, conditional projection, solver, duplicate and singleton query invariance.',
        flush=True,
    )


def run(tag, series, fit_pin, workers):
    global OUT, SCRATCH, MODEL, TMP, BASE, PRIOR, VIEWS, DATA, SIGN
    assert __debug__ and 'F5_REVIEW' not in os.environ and series.isalnum() and 1 <= workers <= b.THREADS
    MODEL, TMP = s.paths(tag, 'rotateA')
    assert b.sha(MODEL / 'issued.json') == fit_pin
    PRIOR = b.get(MODEL / 'issued.json')
    assert not PRIOR['reviewed'] and PRIOR['cohort'] == tag and len(PRIOR['files']) == 96
    assert PRIOR['design'] == b.sha(MODEL / 'design.json')
    spec = b.get(MODEL / 'design.json')
    assert spec['code'] == b.sha(Path(r.__file__)) and spec['forecasts'] == list(r.FORECASTS)
    BASE = s.paths(tag, 'viewsA')[0]
    assert b.sha(BASE / 'issued.json') == spec['fit']
    OUT, SCRATCH = s.paths(tag, series)
    (OUT / 'fits').mkdir(parents=True, exist_ok=True)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    VIEWS, sig = b.views(tag, a.DRUG + m.VARS + ('linked',))
    assert sig == a.AXES[tag]
    DATA = {sd: b.pack(tag, sd) for sd in b.SEEDS}
    doc = OUT / 'design.json'
    rec = dict(
        tag=tag,
        policy='development',
        code=b.sha(Path(__file__)),
        plan=b.sha(Path(__file__).with_name('SHRINK.md')),
        fit=fit_pin,
        forecasts=list(FORECASTS),
        maps=r.DRAWS,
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
    ap.add_argument('--series', default='shrinkA')
    ap.add_argument('--workers', default=b.THREADS, type=int)
    ap.add_argument('--test', action='store_true')
    opt = ap.parse_args()
    with threadpool_limits(1):
        diagnostic()
        if not opt.test:
            run(opt.tag, opt.series, opt.source, opt.workers)
