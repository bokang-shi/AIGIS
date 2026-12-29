"""Exact product-kernel ridge on the span of degree-preserving historical sign changes."""

from concurrent.futures import ProcessPoolExecutor
from collections import deque
from pathlib import Path
import argparse
import time, os, multiprocessing as mp
import numpy as np
from scipy.linalg import solve
from scipy.sparse import coo_matrix
from threadpoolctl import threadpool_limits
import repeat22 as r

a, b, t, v, c = r.a, r.b, r.t, r.v, r.c
SERIES = 'exactA'
ALL = (
    'main',
    'maximum',
    'vertex',
    'global',
    'loose',
    'tight',
    'reassigned',
    'crossed',
    'square',
    'local',
    'language',
    'annotation',
    'extended',
)
DRAWS = tuple(f'fixed{i}' for i in range(r.STRICT))
METHODS = ALL + DRAWS
ALT = ('reassigned', 'crossed', 'square', 'local', 'language', 'annotation')
BLOCK = 256


def cycle_basis(d, p):
    """Columns span the incidence null space on a simple bipartite graph."""
    u, w = c.incidence(d, p)
    n = int(w.max() + 1)
    assert len(np.unique(u.astype('i8') * n + w)) == len(u)
    adj = [[] for _ in range(n)]
    for k, (s, z) in enumerate(zip(u, w, strict=True)):
        adj[s].append((z, k))
        adj[z].append((s, k))
    visited = set()
    depth = np.zeros(n, 'i4')
    up = np.full(n, -1, 'i4')
    edge = np.full(n, -1, 'i4')
    components = 0
    for root in sorted(range(n), key=lambda j: -len(adj[j])):
        if root in visited:
            continue
        components += 1
        visited.add(root)
        queue = deque([root])
        while queue:
            at = queue.popleft()
            for child, k in adj[at]:
                if child in visited:
                    continue
                visited.add(child)
                depth[child] = depth[at] + 1
                up[child], edge[child] = at, k
                queue.append(child)
    assert len(visited) == n
    tree = edge[edge >= 0]
    chords = np.setdiff1d(np.arange(len(d)), tree)
    assert len(chords) == len(d) - n + components
    rows, cols, data = [], [], []
    for j, k in enumerate(chords):
        rows.append(k)
        cols.append(j)
        data.append(1.0)
        left, right = u[k], w[k]
        x, y = -1.0, -1.0
        while left != right:
            if depth[left] >= depth[right]:
                q = edge[left]
                assert q >= 0
                rows.append(q)
                cols.append(j)
                data.append(x)
                x = -x
                left = up[left]
            else:
                q = edge[right]
                assert q >= 0
                rows.append(q)
                cols.append(j)
                data.append(y)
                y = -y
                right = up[right]
        assert x + y == 0.0
    R = coo_matrix((data, (rows, cols)), shape=(len(u), len(chords))).tocsr()
    B = coo_matrix((np.ones(2 * len(u)), (np.tile(np.arange(len(u)), 2), np.r_[u, w])), shape=(len(u), n)).tocsr()
    assert not (B.T @ R).nnz
    assert R[chords].nnz == len(chords) and np.all(R[chords].diagonal() == 1)
    keep = np.flatnonzero(np.diff(R.indptr) > 0)
    return keep, R[keep], components


def contrast(d, p, selected, require=False):
    rows = np.flatnonzero(selected)
    keep, R, components = cycle_basis(d[rows], p[rows])
    retained = rows[keep]
    if require:
        assert len(retained) == len(rows)
    assert 0 < R.shape[1] < R.shape[0]
    out = dict(
        supplied=len(rows),
        directions=R.shape[1],
        kept=R.shape[0],
        components=components,
        length=float(R.nnz / R.shape[1]),
        longest=int(np.diff(R.tocsc().indptr).max()),
    )
    return retained, R, out


def product(left, right, d, p, qd, qp, rows, coeff=None):
    """Blocked exact pair product. At most BLOCK by active-row entries at any one time."""
    i, j = d[rows], p[rows]
    for first in range(0, len(qd), BLOCK):
        take = slice(first, min(first + BLOCK, len(qd)))
        x = (left[qd[take]] @ left[i].T) if coeff is None else (coeff[0][qd[take]] @ left[i].T)
        x *= (right[qp[take]] @ right[j].T) if coeff is None else (coeff[1][qp[take]] @ right[j].T)
        yield take, x


def kernel(x, z, d, p, rows, R, power):
    # Precompute similarities on distinct historical endpoints only.
    dd, di = np.unique(d[rows], return_inverse=True)
    tt, ti = np.unique(p[rows], return_inverse=True)
    di, ti = di.ravel(), ti.ravel()
    a = x[dd] @ x[dd].T
    h = z[tt] @ z[tt].T
    gram = np.zeros((R.shape[1], R.shape[1]))
    rt = R.T.tocsr()
    for begin in range(0, len(rows), BLOCK):
        sl = slice(begin, begin + BLOCK)
        k = a[np.ix_(di[sl], di)]
        k *= h[np.ix_(ti[sl], ti)]
        if power == 2:
            k *= k
        # Sum R_block^T K_block R, touching only the nonempty row coordinates.
        part = R[sl]
        where, rev = np.unique(part.indices, return_inverse=True)
        from scipy.sparse import csr_matrix

        active = csr_matrix((part.data, rev.ravel(), part.indptr), shape=(part.shape[0], len(where)))
        gram[where] += active.T @ ((rt @ k.T).T)
    assert np.max(np.abs(gram - gram.T)) < 1.0e-7
    return gram


def issue(x, z, q, u, d, p, qd, qp, rows, weights, power):
    result = np.empty((len(qd), weights.shape[1]))
    for take, block in product(x, z, d, p, qd, qp, rows, coeff=(q, u)):
        if power == 2:
            block *= block
        result[take] = block @ weights
    assert np.isfinite(result).all()
    return result


def solve_one(gram, R, d, p, rows, labels, penalty):
    rhs = R.T @ labels[rows].astype('d')
    matrix = (R.T @ R).toarray()
    matrix *= penalty
    matrix += gram
    fitted = solve(matrix, rhs, assume_a='pos', overwrite_a=True, check_finite=False)
    coeff = R @ fitted
    for key in (d, p):
        check = coo_matrix(
            (np.ones(len(rows)), (key[rows], np.arange(len(rows)))), shape=(max(key) + 1, len(rows))
        ).tocsr()
        assert np.max(np.abs(check @ coeff)) < 1.0e-7
    direct = gram @ fitted + penalty * (R.T @ coeff)
    np.testing.assert_allclose(direct, rhs, atol=2.0e-7)
    return coeff


def view(x, labels, subset):
    assert x.shape[1] % len(labels) == 0
    cols = x.reshape(len(x), len(labels), -1)
    return cols[:, [labels.index(k) for k in subset]].reshape(len(x), -1) * (len(labels) / len(subset)) ** 0.5


def solve_all(x, z, q, u, d, p, qd, qp, signs, mobile, free, ds, ts):
    rows, R, first = contrast(d, p, mobile, True)
    used, M, second = contrast(d, p, free)
    assert set(rows) <= set(used) and len(rows) > 0
    state = {'rows': rows, 'extension': used, 'ds': ds, 'ts': ts}
    forecast = {}
    actual = signs[:, :1]

    def assign(label, val, out):
        state['w_' + label] = val
        forecast[label] = out

    def main():
        gram = kernel(x, z, d, p, rows, R, 1)
        coeff = solve_one(gram, R, d, p, rows, signs, 1.0)
        results = issue(x, z, q, u, d, p, qd, qp, rows, coeff, 1)
        for idx, name in enumerate(('main', 'maximum', 'global')):
            assign(name, coeff[:, idx], results[:, idx])
        assign('vertex', coeff[:, 3:].mean(1), results[:, 3:].mean(1))
        for idx, name in enumerate(DRAWS):
            forecast[name] = results[:, 3 + idx]
        for name, alpha in [('loose', 0.1), ('tight', 10.0)]:
            tuned = solve_one(gram, R, d, p, rows, actual, alpha)
            assign(name, tuned[:, 0], issue(x, z, q, u, d, p, qd, qp, rows, tuned, 1)[:, 0])
        return b.digest(coeff), b.digest(gram)

    coeff_sign, gram_sign = main()
    for label in ALT:
        x0, z0, q0, u0 = x, z, q, u
        power = 1
        if label == 'reassigned':
            z0 = z[ts]
        if label == 'crossed':
            x0 = x[ds]
        if label == 'square':
            power = 2
        if label == 'local':
            x0, q0 = [view(m, a.DRUG, ('drug_fp',)) for m in (x, q)]
            z0, u0 = [view(m, a.PROT, ('prot_local', 'pair_tr')) for m in (z, u)]
        if label == 'language':
            z0, u0 = [view(m, a.PROT, ('prot_esm', 'prot_protbert')) for m in (z, u)]
        if label == 'annotation':
            z0, u0 = [view(m, a.PROT, a.PROT[6:]) for m in (z, u)]
        gram = kernel(x0, z0, d, p, rows, R, power)
        coeff = solve_one(gram, R, d, p, rows, actual, 1.0)
        value = issue(x0, z0, q0, u0, d, p, qd, qp, rows, coeff, power)
        assign(label, coeff[:, 0], value[:, 0])
        del gram
    gram = kernel(x, z, d, p, used, M, 1)
    coeff = solve_one(gram, M, d, p, used, actual, 1.0)
    assign('extended', coeff[:, 0], issue(x, z, q, u, d, p, qd, qp, used, coeff, 1)[:, 0])
    assert set(forecast) == set(METHODS)
    design = dict(mobile=first, extended=second, coeff=coeff_sign, gram=gram_sign)
    return state, np.column_stack([forecast[k] for k in METHODS]), design


def diagnostic():
    rng = np.random.default_rng(233717)
    # A complete checkerboard plus two leaf edges on an isolated component.
    dd, tt = np.indices((8, 6))
    d, p = np.r_[dd.ravel(), 8, 8], np.r_[tt.ravel(), 6, 7]
    y = (d + p) % 2
    movable, _ = c.possible(d, p, y.astype('i4'))
    assert movable.sum() == 48 and not movable[-2:].any()
    rows, R, card = contrast(d, p, movable, True)
    extended, E, alt = contrast(d, p, np.ones(len(d), bool))
    np.testing.assert_array_equal(rows, extended)
    assert R.shape[1] == E.shape[1] == 35
    x, z = rng.standard_normal((9, 4)), rng.standard_normal((8, 3))
    q, u = rng.standard_normal((4, 4)), rng.standard_normal((5, 3))
    left, right = np.indices((4, 5))
    left, right = left.ravel(), right.ravel()
    gram = kernel(x, z, d, p, rows, R, 1)
    values = np.column_stack((y, y + np.sin(d) + np.cos(p)))
    coeff = solve_one(gram, R, d, p, rows, values, 0.75)
    np.testing.assert_allclose(coeff[:, 0], coeff[:, 1], atol=1.0e-9)
    check = issue(x, z, q, u, d, p, left, right, rows, coeff, 1)
    xx = (x[d[rows], :, None] * z[p[rows], None, :]).reshape(len(rows), -1)
    zz = (q[left, :, None] * u[right, None, :]).reshape(len(left), -1)
    np.testing.assert_allclose(gram, (R.T @ xx) @ (R.T @ xx).T, atol=1.0e-9)
    exact = a.Orthogonal(d[rows], p[rows])
    mat = exact.project(xx)
    response = exact.project(values[rows])
    direct = solve(mat.T @ mat + 0.75 * np.eye(xx.shape[1]), mat.T @ response, assume_a='pos')
    np.testing.assert_allclose(check, zz @ direct, atol=1.0e-8)
    for j in (0, 4, len(left) - 1):
        alone = issue(x, z, q, u, d, p, left[j : j + 1], right[j : j + 1], rows, coeff, 1)
        np.testing.assert_allclose(check[j], alone[0], atol=1.0e-10)
    gram2 = kernel(x, z, d, p, rows, R, 2)
    np.testing.assert_allclose(gram2, (R.T @ ((xx @ xx.T) ** 2)) @ R.toarray(), atol=1.0e-9)
    # Changing the edge order or forest basis leaves the resulting predictor invariant.
    order = rng.permutation(len(d))
    rr, B, _ = contrast(d[order], p[order], movable[order], True)
    gram3 = kernel(x, z, d[order], p[order], rr, B, 1)
    c3 = solve_one(gram3, B, d[order], p[order], rr, values[order], 0.75)
    pred = issue(x, z, q, u, d[order], p[order], left, right, rr, c3, 1)
    np.testing.assert_allclose(pred, check, atol=1.0e-9)
    # End-to-end all arms including the receptor and chemical reassignment controls.
    x = rng.normal(size=(9, len(a.DRUG) * 4))
    z = rng.normal(size=(8, len(a.PROT) * 4))
    q = rng.normal(size=(4, x.shape[1]))
    u = rng.normal(size=(5, z.shape[1]))
    labels = np.column_stack([y, 1 - y, rng.permutation(y), *[y for _ in DRAWS]])
    state, pred, record = solve_all(
        x,
        z,
        q,
        u,
        d,
        p,
        left,
        right,
        labels,
        movable,
        np.ones(len(y), bool),
        rng.permutation(len(x)),
        rng.permutation(len(z)),
    )
    np.testing.assert_allclose(pred[:, 0], -pred[:, 1], atol=1.0e-8)
    np.testing.assert_allclose(pred[:, 0], pred[:, 2], atol=1.0e-8)
    assert record['mobile']['kept'] == 48 and len(state['rows']) == 48 and pred.shape == (20, len(METHODS))
    from tempfile import TemporaryDirectory

    attach(state, np.arange(4), np.arange(3), d, p)
    state['train'] = np.arange(len(y))
    with TemporaryDirectory() as directory:
        archive = Path(directory) / 'model.npz'
        forecasts = Path(directory) / 'issued.npz'
        b.save(archive, **state)
        b.save(forecasts, query=np.arange(len(pred)), score=pred)
        replay = b.array(archive)
        assert set(state) == set(replay)
        assert all(b.digest(replay[k]) == b.digest(x) for k, x in state.items())
        assert b.digest(b.array(forecasts)['score']) == b.digest(pred)
    print('Exact cycle contrasts and receipt roundtrip passed', flush=True)


def attach(state, da, ta, drugs, proteins):
    state.update(drug=da, protein=ta, d=drugs, receptor=proteins)


def worker(task):
    sd, cell = task
    z = DATA[sd]
    i, j = b.cut(z['fold'], cell)
    b.disjoint(z, i, j)
    key = (sd, cell, cell)
    stem = f'{sd}_{cell:02d}'
    receipt = OUT / 'fits' / (stem + '.json')
    model = OUT / 'fits' / (stem + '.npz')
    values = SCRATCH / (stem + '.npz')
    source = ADD / 'fits' / (stem + '.json')
    prev = CYCLE / 'fits' / (stem + '.json')
    history = REP / 'fits' / (stem + '.json')
    assert (
        b.sha(source) == SOURCE['slots'][stem]
        and b.sha(prev) == OLD['jobs'][stem]
        and b.sha(history) == CTRL['files'][stem]
    )
    signed = b.get(history)
    baseline = b.get(source)
    y = z['y'][i].astype('i4')
    assert baseline['cfg']['fit'] == b.digest(i) and baseline['cfg']['test'] == b.digest(j)
    assert not baseline['application_labels'] and not signed['application_labels']
    assert signed['spec']['train'] == b.digest(i) and signed['spec']['held'] == b.digest(j)
    assert baseline['predictions'] == b.sha(source.with_suffix('.npz'))
    earlier = b.get(prev)['sources'][-1]
    assert earlier['role'] == list(key) and earlier['signed'] == b.digest(y)
    cfg = dict(
        seed=sd,
        cell=cell,
        training=b.digest(i),
        held=b.digest(j),
        outcomes=b.digest(y),
        features=b.sha(source),
        cycle=b.sha(prev),
        control=b.sha(history),
        design=SIGN,
    )
    if receipt.exists() and model.exists() and values.exists():
        note = b.get(receipt)
        assert note['spec'] == cfg and note['model'] == b.sha(model) and note['scratch'] == b.sha(values)
        return b.sha(receipt)
    started = time.monotonic()
    (dx, d), (dx0, qd), (tx, p), (tx0, qp) = v.partition(z, i, j)
    d, p, qd, qp = (w.ravel() for w in (d, p, qd, qp))
    signs, info = r.proposals(d, p, y, key, earlier)
    assert b.digest(signs) == signed['labels'] and info == signed['eligible']
    labels = signs[:, [0, 2, 3, *range(3 + r.GLOBAL, len(r.NAMES))]]
    assert labels.shape == (len(i), 3 + r.STRICT)
    active, card = c.possible(d, p, y)
    n = d.astype('i8') * len(tx) + p
    _, ix, count = np.unique(n, return_counts=True, return_inverse=True)
    free = count[ix.ravel()] == 1
    assert not np.any(active & ~free) and active.any()
    seed = baseline['cfg']['seed']
    rng = np.random.default_rng(seed)
    x, q, da = a.axis_features(VIEWS, a.DRUG, dx, dx0, rng)
    zz, u, ta = a.axis_features(VIEWS, a.PROT, tx, tx0, rng)
    with np.load(source.with_suffix('.npz'), allow_pickle=False) as bank:
        np.testing.assert_array_equal(bank['drug'], da)
        np.testing.assert_array_equal(bank['protein'], ta)
    rng = np.random.default_rng([1739387, sd, cell])
    ds, ts = rng.permutation(len(dx)), rng.permutation(len(tx))
    state, pred, details = solve_all(x, zz, q, u, d, p, qd, qp, labels, active, free, ds, ts)
    assert np.isfinite(pred).all()
    attach(state, da, ta, dx[d], tx[p])
    state['train'] = i
    np.testing.assert_allclose(pred[:, METHODS.index('vertex')], pred[:, len(ALL) :].mean(1), atol=1.0e-8)
    check = np.unique([0, len(j) // 2, len(j) - 1])
    alone = issue(x, zz, q, u, d, p, qd[check], qp[check], state['rows'], state['w_main'][:, None], 1)
    np.testing.assert_allclose(pred[check, 0], alone[:, 0], atol=1.0e-8)
    note = dict(
        spec=cfg,
        details=details,
        digest=b.digest(pred),
        rows=len(i),
        applied=len(j),
        application_labels=False,
        labels=b.digest(labels),
        state={k: b.digest(v) for k, v in state.items()},
    )
    if model.exists():
        saved = b.array(model)
        assert len(saved) == len(state) and all(b.digest(saved[k]) == h for k, h in note['state'].items())
    else:
        b.save(model, **state)
    b.save(values, query=j, score=pred)
    note.update(model=b.sha(model), size=model.stat().st_size, scratch=b.sha(values))
    if receipt.exists():
        assert note == b.get(receipt)
    else:
        b.write(receipt, note)
    b.log(
        'Fitted',
        sd,
        cell,
        card['eligible'],
        details['mobile']['directions'],
        details['extended']['directions'],
        note['size'],
        round(time.monotonic() - started, 3),
    )
    return b.sha(receipt)


def paths(tag, series):
    return t.ROOT / series / tag, Path(os.environ['XX_SCR']) / 'km_graph' / series / tag


def run(tag, series, pin, workers):
    global DATA, VIEWS, ADD, CYCLE, REP, SOURCE, OLD, CTRL, SIGN, OUT, SCRATCH
    assert __debug__ and 'F5_REVIEW' not in os.environ and series.isalnum() and 1 <= workers <= b.THREADS
    OUT, SCRATCH = paths(tag, series)
    (OUT / 'fits').mkdir(exist_ok=True, parents=True)
    SCRATCH.mkdir(exist_ok=True, parents=True)
    REP = t.ROOT / r.DESIGN / tag
    assert b.sha(REP / 'issued.json') == pin
    CTRL = b.get(REP / 'issued.json')
    assert not CTRL['reviewed'] and CTRL['design'] == b.sha(REP / 'design.json') and CTRL['tag'] == tag
    prior = b.get(REP / 'design.json')
    assert prior['code'] == b.sha(Path(r.__file__))
    ADD = t.ROOT / a.SERIES / tag
    CYCLE = t.ROOT / r.bridge.SERIES / tag
    assert prior['prior'] == b.sha(ADD / 'issued.json') and prior['controls'] == b.sha(CYCLE / 'issued.json')
    SOURCE = b.get(ADD / 'issued.json')
    OLD = b.get(CYCLE / 'issued.json')
    assert not SOURCE['reviewed'] and not OLD['reviewed']
    VIEWS, version = b.views(tag, a.DRUG + a.PROT)
    assert version == a.AXES[tag]
    DATA = {sd: b.pack(tag, sd) for sd in b.SEEDS}
    doc = OUT / 'design.json'
    settings = dict(
        cohort=tag,
        code=b.sha(Path(__file__)),
        plan=b.sha(Path(__file__).with_name('SUBSPACE.md')),
        source=pin,
        arms=list(METHODS),
        axes=version,
        restriction='development',
    )
    if not doc.exists():
        b.write(doc, settings)
    assert settings == b.get(doc)
    SIGN = b.sha(doc)
    task = [(sd, cell) for sd in b.SEEDS for cell in range(16)]
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('fork')) as pool:
        digests = list(pool.map(worker, task, chunksize=1))
    files = {f'{sd}_{c:02d}': digest for (sd, c), digest in zip(task, digests, strict=True)}
    seal = OUT / 'issued.json'
    record = dict(cohort=tag, files=files, design=SIGN, reviewed=False)
    if not seal.exists():
        b.write(seal, record)
    assert b.get(seal) == record
    b.log('Closed', tag, b.sha(seal))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('tag', choices=list(a.AXES))
    ap.add_argument('--source')
    ap.add_argument('--series', default=SERIES)
    ap.add_argument('--test', action='store_true')
    ap.add_argument('--workers', type=int, default=min(16, b.THREADS))
    args = ap.parse_args()
    with threadpool_limits(1):
        diagnostic()
        if not args.test:
            run(args.tag, args.series, args.source, args.workers)
