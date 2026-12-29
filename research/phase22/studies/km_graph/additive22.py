"""Strict historical additive transfer and nuisance-projected interactions."""

from pathlib import Path
import argparse, os, time, multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu
from scipy.linalg import solve
from scipy.special import expit
from threadpoolctl import threadpool_limits
import bridge_train22 as t

b, v = t.b, t.v
DRUG = ('drug_fp', 'drug_raw', 'drug_middle', 'drug_graph', 'drug_end')
PROT = (
    'prot_local',
    'pair_tr',
    'pair_quad',
    'prot_esm',
    'prot_protbert',
    'prot_pattern',
    'bio_domain',
    'bio_molecular',
    'bio_pathway',
    'bio_cavity',
    'bio_region',
    'bio_whole',
)
SCALE = (1.0, 3.0, 9.0)
RANDOM = (74003, 93187, 149561)
LANDMARKS = 64
PAIR_WIDTH = 512
AXES = v.AXES
SERIES = 'additiveA'
ARMS = (
    'policy',
    'rate',
    'history',
    'history_d',
    'history_t',
    'landmark',
    'landmark_d',
    'landmark_t',
    'weighted',
    'combined',
    'averaged',
)
INTER = ('raw', 'exact', 'permuted')
PLANS = ('policy', 'rate', 'history')


def collect(d, t, y):
    nd = np.bincount(d)
    nt = np.bincount(t)
    n = len(nd)
    count = np.bincount(d, weights=y)
    concentration = np.bincount(d, weights=np.log1p(nt[t])) / nd
    volume = np.log1p(nd)
    repeats = np.bincount(d, weights=(nt[t] == 1).astype(float)) / nd
    n_partner = np.bincount(np.unique(d.astype('i8') * len(nt) + t) // len(nt))
    assert len(n_partner) == n and np.all(nd > 0) and np.all(nt > 0)
    policy = np.column_stack([volume, nd == 1, concentration, repeats, np.log1p(n_partner), n_partner / nd])
    trend = np.column_stack([count / nd, (count + 1) / (nd + 2), (count + 0.5) / (nd + 1)])
    return policy.astype('f'), trend.astype('f'), nd.astype('f')


def encode(views, which, source, received, history):
    policy, rate, n = history
    assert not np.intersect1d(source, received).size
    aggregate = [[], []]
    for kernel in v.similarity(views, which, received, source):
        for p in SCALE:
            w = kernel**p
            mass = w.sum(1)
            hit = w.max(1)
            w /= np.maximum(mass[:, None], 1.0e-9)
            w[mass < 1.0e-9] = 1.0 / len(source)
            denom = np.maximum(w @ n, 1.0e-7)
            x = w @ policy
            d = np.column_stack((np.log1p(mass), hit, (w * w).sum(1), np.log1p(denom), x))
            r = np.column_stack((w @ rate, (w @ (n * rate[:, 0])) / denom))
            aggregate[0].append(d)
            aggregate[1].append(r)
    return tuple(np.column_stack(parts).astype('d') for parts in aggregate)


def profiles(z, views, i, j):
    (d, ld), (qd, qdrow), (u, lu), (qt, qtrow) = v.partition(z, i, j)
    train = z['y'][i].astype('f')
    ld, lu = ld.ravel(), lu.ravel()
    target = {}
    for axis, inputs, source, query, reverse in [
        ('chemical', (ld, lu), d, qd, qdrow),
        ('protein', (lu, ld), u, qt, qtrow),
    ]:
        fields = encode(views, axis, source, query, collect(*inputs, train))
        for key, data in zip(PLANS[:2], fields, strict=True):
            target[key + '_' + axis] = data[reverse.ravel()]
    return target


def history(z, views, i, j):
    folds = z['fold'][i]
    inner = {}
    counts = np.zeros(len(i), 'i4')
    proofs = []
    for group in np.unique(folds):
        left, right = b.cut(folds, int(group))
        a, q = i[left], i[right]
        b.disjoint(z, a, q)
        b.disjoint(z, a, j)
        b.disjoint(z, q, j)
        fields = profiles(z, views, a, q)
        for key, mat in fields.items():
            inner.setdefault(key, np.full((len(i), mat.shape[1]), np.nan))[right] = mat
        counts[right] += 1
        proofs.append(
            dict(
                role=int(group),
                fit=b.digest(a),
                applied=b.digest(q),
                labels=b.digest(z['y'][a]),
                training=len(a),
                receiving=len(q),
            )
        )
    assert len(proofs) == 9 and np.all(counts == 1)
    applied = profiles(z, views, i, j)
    assert all(np.isfinite(h).all() for h in [*inner.values(), *applied.values()])
    return inner, applied, proofs


def centre(A, Q, scale_floor=0.001):
    centre = A.mean(0)
    sigma = np.maximum(A.std(0), scale_floor)
    norm = lambda x: np.clip((x - centre) / sigma, -5, 5)
    return norm(A), norm(Q), centre, sigma


def logistic(x, y):
    x = np.column_stack((np.ones(len(y)), x))
    w = np.zeros(x.shape[1])
    reg = np.full_like(w, 90.0)
    reg[0] = 1.0e-6

    def loss(w):
        z = x @ w
        return np.logaddexp(0, (1 - 2 * y) * z).sum() + 0.5 * reg @ (w * w)

    val = loss(w)
    for iteration in range(24):
        p = expit(x @ w)
        g = x.T @ (p - y) + reg * w
        if np.linalg.norm(g, ord=np.inf) < 1.0e-6:
            break
        a = x.T @ (x * (p * (1 - p))[:, None])
        a.flat[:: len(w) + 1] += reg
        delta = solve(a, g, assume_a='pos')
        for i in range(25):
            candidate = w - delta * (0.5**i)
            step = loss(candidate)
            if step <= val + 1.0e-10:
                break
        assert step <= val + 1.0e-9
        w, val = candidate, step
        if np.max(abs(delta * (0.5**i))) < 1.0e-9:
            break
    grad = x.T @ (expit(x @ w) - y) + reg * w
    assert np.max(abs(grad)) < 1.0e-3, np.max(abs(grad))
    return w


def normjoin(bank, selected):
    x = selected if selected != 'history' else None
    keys = [x] if x else ['policy', 'rate']
    return [np.column_stack([bank[k + '_' + axis] for k in keys]) for axis in ('chemical', 'protein')]


def calibrate(inner, applied, y, output, state):
    for name in PLANS:
        d, t = normjoin(inner, name)
        a, c = normjoin(applied, name)
        width = d.shape[1]
        x, g, mu, sigma = centre(np.column_stack((d, t)), np.column_stack((a, c)))
        w = logistic(x, y)
        state[name + '_w'] = w
        state[name + '_mean'] = mu
        state[name + '_std'] = sigma
        first = g[:, :width] @ w[1 : width + 1]
        second = g[:, width:] @ w[width + 1 :]
        output[name] = w[0] + first + second
        if name == 'history':
            output['history_d'] = first
            output['history_t'] = second
        np.testing.assert_allclose(output[name], np.column_stack((np.ones(len(g)), g)) @ w, atol=1.0e-9)


def axis_features(views, keyset, source, query, rng):
    assert not np.intersect1d(source, query).size
    a = rng.choice(source, min(len(source), LANDMARKS), replace=False)
    ids = np.r_[source, query]
    levels = []
    for key in keyset:
        sample = views[key][np.ix_(ids, a)].astype('d')
        reference = sample[: len(source)]
        average = reference.mean(0)
        normalised = sample - average
        norm = np.linalg.norm(normalised, axis=1, keepdims=True)
        healthy = np.max(abs(sample), axis=1, keepdims=True) > 1.0e-9
        levels.append(np.where(healthy, normalised / np.maximum(norm, 1.0e-7), 0))
    x = np.column_stack(levels) / len(keyset) ** 0.5
    return x[: len(source)], x[len(source) :], a


def ridge(x, y, penalty=1.0, w=None):
    if w is None:
        w = np.ones(len(y))
    w = w / w.mean()
    centre = (w @ x) / len(x)
    baseline = (w @ y) / len(x)
    z = x - centre
    a = z.T @ (z * w[:, None])
    a.flat[:: a.shape[1] + 1] += penalty
    theta = solve(a, z.T @ ((y - baseline) * w), assume_a='pos')
    return theta, baseline - centre @ theta


def incidence(d, t):
    a = int(d.max()) + 1
    b = t + a
    m = int(b.max()) + 1
    rows = np.arange(len(d))
    n, components = connected_components(coo_matrix((np.ones(len(d)), (d, b)), shape=(m, m)), directed=False)
    highest = np.argsort(-np.bincount(np.r_[d, b]), kind='stable')
    remove = highest[np.unique(components[highest], return_index=True)[1]]
    assert len(remove) == n
    cols = np.ones(m, bool)
    cols[remove] = False
    z = coo_matrix((np.ones(2 * len(d)), (np.r_[rows, rows], np.r_[d, b])), shape=(len(d), m)).tocsc()[:, cols].tocsc()
    return z


class Orthogonal:
    def __init__(self, d, t):
        self.struct = incidence(d, t)
        self.factor = splu((self.struct.T @ self.struct).tocsc())

    def project(self, x):
        z = self.struct
        source = x.astype('d')
        fitted = z @ self.factor.solve(z.T @ source)
        residual = source - fitted
        assert np.max(abs(z.T @ residual)) < 1.0e-6
        return residual


def exact_model(d, t, y, x, xt, q, qt, out, state):
    proj = Orthogonal(d, t)
    residual = proj.project(y)
    score = {name: [] for name in INTER}
    evidence = dict(
        residual_degrees=len(y) - proj.struct.shape[1],
        residual_energy=float((residual @ residual) / np.sum((y - y.mean()) ** 2)),
    )
    for k, seed in enumerate(RANDOM):
        rng = np.random.default_rng(seed)
        a = rng.standard_normal((x.shape[1], PAIR_WIDTH))
        u = rng.standard_normal((xt.shape[1], PAIR_WIDTH))
        scale = PAIR_WIDTH**0.5
        design = (x @ a)[d] * (xt @ u)[t] / scale
        apply = (q @ a) * (qt @ u) / scale
        # Projection annihilates arbitrary additive identity effects in both
        # the training outcome and all columns. No held-design projection occurs.
        purged = proj.project(design)
        test = proj.project(y + np.sin(d) + np.cos(t))
        np.testing.assert_allclose(test, residual, atol=1.0e-7)
        if k == 0:
            proof = design[:, :4] + np.sin(d)[:, None] + np.cos(t)[:, None]
            np.testing.assert_allclose(proj.project(proof), purged[:, :4], atol=1.0e-7)
        theta, beta = ridge(design, y, penalty=1.0)
        name = 'pair' + str(k)
        state[name + '_plain'] = np.r_[theta, beta]
        score['raw'].append(apply @ theta + beta)
        shuffled = proj.project(rng.permutation(y))
        targets = np.column_stack((residual, shuffled))
        a = purged.T @ purged
        a.flat[:: len(a) + 1] += 1.0
        weights = solve(a, purged.T @ targets, assume_a='pos')
        state[name + '_exact'] = weights
        estimated = apply @ weights
        for j, arm in enumerate(('exact', 'permuted')):
            score[arm].append(estimated[:, j])
    for name, vals in score.items():
        out[name] = np.mean(vals, axis=0)
    return evidence


def fit(z, views, i, j, seed):
    b.disjoint(z, i, j)
    y = z['y'][i].astype('d')
    rng = np.random.default_rng(seed)
    output = {}
    state = {}
    inner, outer, proof = history(z, views, i, j)
    calibrate(inner, outer, y, output, state)
    (D, d), (Q, qd), (T, ti), (P, qt) = v.partition(z, i, j)
    d, qd, ti, qt = [a.ravel() for a in (d, qd, ti, qt)]
    x, app, da = axis_features(views, DRUG, D, Q, rng)
    xt, appt, pa = axis_features(views, PROT, T, P, rng)
    state['drug'] = da
    state['protein'] = pa
    q = app[qd]
    qp = appt[qt]
    features = np.column_stack([x[d], xt[ti]])
    for tag, weights in [('landmark', None), ('weighted', 1.0 / np.sqrt(np.bincount(d)[d] * np.bincount(ti)[ti]))]:
        coef, offset = ridge(features, y, penalty=2.0, w=weights)
        a = q @ coef[: q.shape[1]]
        e = qp @ coef[q.shape[1] :]
        output[tag] = a + e + offset
        state[tag + '_w'] = np.r_[coef, offset]
        if tag == 'landmark':
            output['landmark_d'] = a
            output['landmark_t'] = e
    del features
    evidence = exact_model(d, ti, y, x, xt, q, qp, output, state)
    output['combined'] = output['landmark'] + output['exact']
    output['averaged'] = 0.5 * (output['landmark'] + output['weighted']) + 0.25 * output['history']
    for label in ('history', 'landmark'):
        for short, idx in [('d', qd), ('t', qt)]:
            component = output[label + '_' + short]
            _, first = np.unique(idx, return_index=True)
            np.testing.assert_allclose(component, component[first][idx], atol=1.0e-9)
            output[label + '_' + short] = component[first][idx]
    assert set(output) == set(ARMS + INTER)
    return output, state, proof, evidence


def diagnostic():
    rng = np.random.default_rng(191333)
    drug, target = np.indices((16, 12))
    drug = drug.ravel()
    target = target.ravel()
    cell = (drug // 4) * 4 + (target // 3)
    z = dict(y=rng.integers(0, 2, size=len(cell)), drug=drug, t=target, fold=cell, dc=drug // 4, tc=target // 3)
    views = {k: rng.random((n, n), dtype='f') for keys, n in [(DRUG, 16), (PROT, 12)] for k in keys}
    i, j = b.cut(cell, 6)
    out, _, _, record = fit(z, views, i, j, 184)
    assert record['residual_degrees'] == (len(np.unique(drug[i])) - 1) * (len(np.unique(target[i])) - 1)
    shuffled = j[::-1]
    z['y'][j] = 1 - z['y'][j]
    other, _, _, _ = fit(z, views, i, shuffled, 184)
    for k in out:
        np.testing.assert_allclose(out[k], other[k][::-1], atol=1.0e-7)
    subset = j[:1]
    partial, _, _, _ = fit(z, views, i, subset, 184)
    for k in out:
        np.testing.assert_allclose(out[k][:1], partial[k], atol=1.0e-4)
    for name in ('policy', 'rate', 'history', 'landmark', 'weighted', 'averaged'):
        u = out[name].reshape(4, 3)
        np.testing.assert_allclose(u - u[:, 0:1] - u[0:1] + u[0, 0], 0, atol=1.0e-7)
    a = profiles(z, views, i, j)
    z['y'][i] = 1 - z['y'][i]
    alt = profiles(z, views, i, j)
    for name in ('policy_chemical', 'policy_protein'):
        np.testing.assert_array_equal(a[name], alt[name])
    print('Held signs, singletons, batch reordering, additive scores, nuisance and policy controls passed.', flush=True)


def worker(task):
    start = time.monotonic()
    sd, cell = task
    z = DATA[sd]
    i, j = b.cut(z['fold'], cell)
    b.disjoint(z, i, j)
    seed = sd * 713 + cell * 2141
    stem = ROOT / 'fits' / f'{sd}_{cell:02d}'
    receipt = stem.with_suffix('.json')
    path = stem.with_suffix('.npz')
    design = dict(
        sd=sd, cell=cell, seed=seed, fit=b.digest(i), test=b.digest(j), training=b.digest(z['y'][i]), settings=SIGN
    )
    if receipt.exists():
        info = b.get(receipt)
        assert info['cfg'] == design and b.sha(path) == info['predictions']
        return b.sha(receipt)
    scores, weights, proof, details = fit(z, VIEW, i, j, seed)
    estimates = np.column_stack([scores[k] for k in ARMS + INTER])
    assert np.isfinite(estimates).all()
    payload = dict(**weights, values=estimates)
    b.save(path, **payload)
    with np.load(path, allow_pickle=False) as f:
        for key, w in payload.items():
            np.testing.assert_array_equal(w, f[key])
    elapsed = time.monotonic() - start
    b.write(
        receipt,
        dict(
            cfg=design,
            bank=proof,
            measure=details,
            seconds=elapsed,
            application_labels=False,
            models={k: b.digest(x) for k, x in weights.items()},
            predictions=b.sha(path),
            scores=b.digest(estimates),
            size=path.stat().st_size,
        ),
    )
    b.log('Wrote', sd, cell, path.stat().st_size, round(elapsed, 3))
    return b.sha(receipt)


def config(tag):
    return dict(
        tag=tag,
        axes=AXES[tag],
        code={k: b.sha(Path(__file__).with_name(k)) for k in ('ADDITIVE.md', 'additive22.py', 'bridge_views22.py')},
        methods=list(ARMS + INTER),
        chemical=list(DRUG),
        protein=list(PROT),
        seeds=list(RANDOM),
        width=PAIR_WIDTH,
        landmarks=LANDMARKS,
        powers=list(SCALE),
        allocations=b.SEEDS,
    )


def run(tag, series, workers):
    global VIEW, DATA, ROOT, SIGN
    assert __debug__ and 'F5_REVIEW' not in os.environ and tag in AXES and series.isalnum()
    assert 1 <= workers <= b.THREADS
    root = t.ROOT / series / tag
    ROOT = root
    (root / 'fits').mkdir(parents=True, exist_ok=True)
    doc = root / 'design.json'
    spec = config(tag)
    if not doc.exists():
        b.write(doc, spec)
    assert b.get(doc) == spec
    SIGN = b.sha(doc)
    VIEW, stamp = b.views(tag, DRUG + PROT)
    assert stamp == AXES[tag]
    DATA = {sd: b.pack(tag, sd) for sd in b.SEEDS}
    tasks = [(sd, m) for sd in b.SEEDS for m in range(16)]
    b.log('Prepared', tag, len(tasks), workers)
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('fork')) as pool:
        outputs = list(pool.map(worker, tasks, chunksize=1))
    entries = {f'{sd}_{m:02d}': pin for (sd, m), pin in zip(tasks, outputs, strict=True)}
    proof = dict(cohort=tag, design=SIGN, slots=entries, reviewed=False)
    signature = root / 'issued.json'
    if not signature.exists():
        b.write(signature, proof)
    assert b.get(signature) == proof
    b.log('Closed', tag, len(outputs), b.sha(signature))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cohort', choices=list(AXES))
    ap.add_argument('--test', action='store_true')
    ap.add_argument('--series', default=SERIES)
    ap.add_argument('--workers', default=b.THREADS, type=int)
    cfg = ap.parse_args()
    with threadpool_limits(1):
        diagnostic()
        if not cfg.test:
            run(cfg.cohort, cfg.series, cfg.workers)
