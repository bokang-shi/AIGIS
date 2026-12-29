"""Secondary synthetic historical intervention on catalogue residuals. Never changes receiving vectors."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os, argparse, multiprocessing as mp, time
import numpy as np
from scipy.linalg import qr
from scipy.optimize import brentq
from threadpoolctl import threadpool_limits
import matched_views22 as m

s, b, a, v, c = m.s, m.b, m.a, m.v, m.c
KINDS = ('free', 'exposure', 'conditional', 'strict_size', 'binned_size')
DRAWS = 8
ROOT = 'rotateA'
SEED = 23358719
FORECASTS = tuple(m.FAMILIES) + tuple(
    f'{group}_{kind}{draw}' for kind in KINDS for draw in range(DRAWS) for group in m.FAMILIES
)


def basis(A, C, avail, degree, pos, linked, kind):
    code = np.column_stack((avail, linked))
    _, idx = np.unique(code, axis=0, return_inverse=True)
    out = []
    for group in np.unique(idx):
        ids = np.flatnonzero(idx.ravel() == group)
        if len(ids) < 3 or not avail[ids].any():
            continue
        d, t = degree[ids], pos[ids]
        M = np.column_stack((np.ones(len(ids)), d, t, np.log1p(d), (t + 0.5) / (d + 1)))
        if kind == 'free':
            M = M[:, :1]
        elif kind == 'conditional':
            M = np.column_stack((M, A[ids]))
        else:
            assert kind == 'exposure'
        # Column normalization avoids a rank decision dominated by a high-degree receptor.
        M = M / np.maximum(1e-14, np.linalg.norm(M, axis=0, keepdims=True))
        Q, R, _ = qr(M, mode='full', pivoting=True)
        rank = int((np.abs(np.diag(R)) > 1e-11).sum())
        U = Q[:, rank:]
        if U.shape[1] < 2:
            continue
        assert np.max(abs(M.T @ U)) < 1e-9
        out.append((ids, M, U, U.T @ C[ids]))
    return out


def rotate(C, groups, rng):
    L = np.zeros_like(C)
    J = np.zeros_like(C)
    for ids, M, U, E in groups:
        pair = rng.permutation(len(E))[: 2 * (len(E) // 2)].reshape(-1, 2)
        a, b = pair.T
        V = np.zeros_like(E)
        V[a] = -E[b]
        V[b] = E[a]
        J[ids] = U @ V
        V[a] = E[a]
        V[b] = E[b]
        L[ids] = U @ V
    return L, J


def energy(E, w):
    return float(np.einsum('ij,ij,i->', E, E, w))


def dose(L, J, w, target):
    if target < 1e-24:
        return 0.0, True
    a, b = energy(L, w), energy(J, w)
    c = 2 * float(np.einsum('ij,ij,i->', L, J, w))

    def f(theta):
        x = np.cos(theta) - 1
        y = np.sin(theta)
        return a * x * x + b * y * y + c * x * y - target

    intervals = np.linspace(0, np.pi, 129)
    error = f(intervals)
    hit = np.flatnonzero(error >= 0)
    if len(hit):
        i = hit[0]
        return float(brentq(f, intervals[i - 1], intervals[i])), True
    return float(intervals[int(error.argmax())]), False


def cases(A, C, avail, degree, pos, linked, active_count, key):
    maps = {name: m.maps(degree, pos, avail, linked, name, key) for name in m.KINDS}
    gram = C.T @ C
    heavy = degree >= np.quantile(degree, 0.90, method='higher')
    total = energy(C, active_count)
    assert total > 0
    for j, rule in enumerate(KINDS[:3]):
        blocks = basis(A, C, avail, degree, pos, linked, rule)
        size = sum(2 * (U.shape[1] // 2) for _, _, U, _ in blocks)
        for n in range(DRAWS):
            L, J = rotate(C, blocks, np.random.default_rng([SEED, *key, j, n]))
            treatments = [(rule, np.pi / 2, True, 0.0)]
            if rule == 'exposure':
                for k in m.KINDS:
                    target = energy(C[maps[k][n]] - C, active_count)
                    theta, matched = dose(L, J, active_count, target)
                    treatments.append((k + '_size', theta, matched, target))
            for kind, theta, matched, target in treatments:
                delta = (np.cos(theta) - 1) * L + np.sin(theta) * J
                V = C + delta
                assert np.isfinite(V).all()
                cov = float(np.max(abs(gram - V.T @ V)))
                mean = max([float(np.max(abs(M.T @ delta[ids]))) for ids, M, _, _ in blocks] + [0.0])
                cross = float(np.max(abs(A.T @ delta)))
                trend = float(np.max(abs(np.column_stack((degree, pos)).T @ delta)))
                assert mean < 2e-8 and cov < 2e-8
                if rule != 'free':
                    assert trend < 2e-6
                if rule == 'conditional':
                    assert cross < 2e-8
                change = energy(delta, active_count)
                if matched and kind.endswith('size'):
                    assert abs(change - target) < 1e-7
                moved = np.linalg.norm(delta, axis=1) > 1e-9
                info = dict(
                    kind=kind,
                    draw=n,
                    units=len(C),
                    angle=float(theta),
                    matched=int(matched),
                    groups=len(blocks),
                    directions=size,
                    moved=int(moved.sum()),
                    mobile=int(active_count.sum()),
                    changed=int(active_count[moved].sum()),
                    high=int(active_count[heavy].sum()),
                    changed_high=int(active_count[moved & heavy].sum()),
                    total=total,
                    change=change,
                    target=target,
                    cov=cov,
                    mean=mean,
                    cross=cross,
                    trend=trend,
                    norm_error=float(np.max(abs(np.linalg.norm(V, axis=1) - np.linalg.norm(C, axis=1)))),
                )
                yield kind, n, V, info


def fit(x, z, q, u, d, p, qd, qp, labels, active, linked, key):
    rows, R, _ = s.contrast(d, p, active, True)
    degree = np.bincount(p)
    pos = np.bincount(p, weights=labels).astype('i8')
    weights = np.bincount(p[active], minlength=len(degree))
    avail = np.linalg.norm(z.reshape(len(z), len(m.VARS), -1)[:, len(m.SEQ) : len(m.FULL)], axis=2) > 1e-12
    A = s.view(z, m.VARS, m.SEQ)
    C = s.view(z, m.VARS, m.CAT)
    Qc = s.view(u, m.VARS, m.CAT)
    Qf = s.view(u, m.VARS, m.FULL)
    np.testing.assert_allclose(np.column_stack((A, C)) / np.sqrt(2), s.view(z, m.VARS, m.FULL), rtol=1e-12, atol=1e-12)
    pins = {}
    scores = {}
    shifts = []

    def two(tag, V):
        for name, ref, query in [('full', np.column_stack((A, V)) / np.sqrt(2), Qf), ('catalogue', V, Qc)]:
            G = s.kernel(x, ref, d, p, rows, R, 1)
            coef = s.solve_one(G, R, d, p, rows, labels[:, None], 1)
            out = s.issue(x, ref, q, query, d, p, qd, qp, rows, coef, 1)[:, 0]
            assert np.isfinite(out).all()
            scores[name + tag] = out
            pins[name + tag] = b.digest(coef[:, 0])

    two('', C)
    for kind, n, V, info in cases(A, C, avail, degree, pos, linked, weights, key):
        two('_' + kind + str(n), V)
        shifts.append(info)
    assert set(scores) == set(FORECASTS) and len(shifts) == len(KINDS) * DRAWS
    return np.column_stack([scores[k] for k in FORECASTS]), pins, shifts


def worker(task):
    sd, cell = task
    began = time.monotonic()
    z = DATA[sd]
    i, j = b.cut(z['fold'], cell)
    b.disjoint(z, i, j)
    stem = f'{sd}_{cell:02d}'
    base = MODEL / 'fits' / (stem + '.json')
    model = base.with_suffix('.npz')
    archive = TMP / (stem + '.npz')
    assert b.sha(base) == PRIOR['files'][stem]
    source = b.get(base)
    assert source['model'] == b.sha(model) and source['issued'] == b.sha(archive)
    labels = z['y'][i].astype('i4')
    ref = source['spec']
    assert ref['train'] == b.digest(i) and ref['held'] == b.digest(j) and not source['held_outcomes']
    assert ref['training_labels'] == b.digest(labels) and ref['design'] == PRIOR['design']
    spec = dict(
        sd=sd,
        cell=cell,
        train=b.digest(i),
        held=b.digest(j),
        prior=b.sha(base),
        training_labels=b.digest(labels),
        design=SIGN,
    )
    receipt = OUT / 'fits' / (stem + '.json')
    issued = SCRATCH / (stem + '.npz')
    if receipt.exists() and issued.exists():
        check = b.get(receipt)
        assert check['spec'] == spec and b.sha(issued) == check['issued']
        return b.sha(receipt)
    (dx, d), (dq, qd), (tx, p), (tq, qp) = v.partition(z, i, j)
    d, p, qd, qp = (h.ravel() for h in (d, p, qd, qp))
    rng = np.random.default_rng(sd * 713 + cell * 2141)
    first, q, da = a.axis_features(VIEWS, a.DRUG, dx, dq, rng)
    second, u, ta = a.axis_features(VIEWS, m.VARS, tx, tq, rng)
    active, _ = c.possible(d, p, labels)
    linked = VIEWS['linked'][tx].astype(bool)
    with np.load(model, allow_pickle=False) as previous:
        np.testing.assert_array_equal(da, previous['drug'])
        np.testing.assert_array_equal(ta, previous['protein'])
        np.testing.assert_array_equal(np.flatnonzero(active), previous['kept'])
    result, pins, shifts = fit(first, second, q, u, d, p, qd, qp, labels, active, linked, (sd, cell))
    prior = b.array(archive)
    np.testing.assert_array_equal(prior['query'], j)
    replay = prior['score'][:, :2]
    diff = float(np.max(abs(result[:, :2] - replay)))
    np.testing.assert_allclose(result[:, :2], replay, atol=1e-8, rtol=1e-8)
    result[:, :2] = replay
    assert result.shape == (len(j), len(FORECASTS))
    b.save(issued, query=j, score=result)
    record = dict(
        spec=spec,
        coefficients=pins,
        shifts=shifts,
        score=b.digest(result),
        issued=b.sha(issued),
        held_outcomes=False,
        drift=diff,
    )
    if not receipt.exists():
        b.write(receipt, record)
    assert b.get(receipt) == record
    b.log('Fitted', sd, cell, len(d), int(active.sum()), len(FORECASTS), round(time.monotonic() - began, 3))
    return b.sha(receipt)


def diagnostic():
    rng = np.random.default_rng(584551)
    d, p = np.indices((8, 8))
    d, p = d.ravel(), p.ravel()
    y = ((d + p) % 2).astype('i4')
    active = c.possible(d, p, y)[0]
    true = np.ones(8, bool)
    features = dict(
        x=rng.normal(size=(8, len(a.DRUG) * 2)),
        z=rng.normal(size=(8, len(m.VARS) * 2)),
        q=rng.normal(size=(5, len(a.DRUG) * 2)),
        u=rng.normal(size=(4, len(m.VARS) * 2)),
    )
    left, right = np.indices((5, 4))
    pred, signs, shifts = fit(
        **features, d=d, p=p, qd=left.ravel(), qp=right.ravel(), labels=y, active=active, linked=true, key=(71, 3)
    )
    assert pred.shape == (20, len(FORECASTS)) and set(signs) == set(FORECASTS)
    assert all(k['changed'] >= 6 and k['directions'] == 6 for k in shifts if k['kind'] == 'exposure')
    count = 50
    degree = rng.integers(1, 27, size=count)
    a1 = rng.normal(size=(count, 8))
    c1 = rng.normal(size=(count, 12))
    masks = np.ones((count, 6), bool)
    shifts = list(cases(a1, c1, masks, degree, degree // 2, np.ones(count, bool), degree, (7, 1)))
    for kind, n, V, info in shifts:
        np.testing.assert_allclose(V.T @ V, c1.T @ c1, atol=1e-10)
        if kind == 'conditional':
            np.testing.assert_allclose(a1.T @ V, a1.T @ c1, atol=1e-10)
        if kind != 'free':
            np.testing.assert_allclose(degree @ V, degree @ c1, atol=1e-10)
        if kind.endswith('size') and info['matched']:
            assert abs(info['target'] - info['change']) < 1e-8
    print('Residual rotations, exact moments, matched displacement and fit tests passed.', flush=True)


def run(tag, series, fit_pin, workers):
    global OUT, SCRATCH, MODEL, TMP, PRIOR, VIEWS, DATA, SIGN
    assert __debug__ and 'F5_REVIEW' not in os.environ and series.isalnum() and 1 <= workers <= b.THREADS
    MODEL, TMP = s.paths(tag, 'viewsA')
    assert b.sha(MODEL / 'issued.json') == fit_pin
    PRIOR = b.get(MODEL / 'issued.json')
    assert not PRIOR['reviewed'] and PRIOR['cohort'] == tag and len(PRIOR['files']) == 96
    assert PRIOR['design'] == b.sha(MODEL / 'design.json')
    spec = b.get(MODEL / 'design.json')
    assert spec['code'] == b.sha(Path(m.__file__)) and spec['forecasts'] == list(m.FORECASTS)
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
        plan=b.sha(Path(__file__).with_name('ROTATE.md')),
        fit=fit_pin,
        forecasts=list(FORECASTS),
        maps=DRAWS,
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
