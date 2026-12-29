"""Transport within-panel ordinal contrasts to chemically and biologically unseen partners."""

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse, time, os, multiprocessing as mp
import numpy as np
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
import shrink22 as h

m, s, b, a, v = h.m, h.s, h.b, h.a, h.v
NULLS = 8
SEED = 2309847
NULL = tuple('shuffle' + str(j) for j in range(NULLS))
TYPES = ('rank', 'close', 'metric', 'support', *NULL)
ROUTES = ('protein', 'drug')
POLICY = ('static', 'relative')
FORECASTS = tuple(
    f'{axis}_{policy}_{basis}_{name}'
    for axis in ROUTES
    for policy in POLICY
    for basis in ('near', 'broad')
    for name in TYPES
)


def donor(bank, y, key):
    degree = np.bincount(bank)
    count = np.bincount(bank, weights=y).astype('i8')
    assert np.min(degree) > 0 and set(np.unique(y)) == {0, 1}
    h = (4.0 * count * (degree - count)) / degree
    keep = h > 0
    assert keep.sum() > 1
    order = np.argsort(bank, kind='stable')
    starts = np.r_[0, np.cumsum(degree[:-1])]
    groups = {}
    rng = np.random.default_rng([SEED, *key])
    state = np.broadcast_to(y, (NULLS, len(y))).copy()
    for size in np.unique(degree):
        indices = np.flatnonzero(degree == size)
        rows = order[starts[indices, None] + np.arange(size)[None, :]]
        assert np.all(bank[rows] == indices[:, None])
        np.testing.assert_array_equal(count[indices], y[rows].sum(-1))
        for j in range(NULLS):
            state[j, rows] = rng.permuted(y[rows], axis=1)
            np.testing.assert_array_equal(state[j, rows].sum(1), count[indices])
        groups[int(size)] = indices, rows
    weights = np.column_stack((h / (4 + h), degree / (4.0 + degree)))
    return groups, weights, state


def normalize(weights, similarity):
    assert np.isfinite(similarity).all() and similarity.min() >= 0 and similarity.max() <= 1.00001
    prior = weights / weights.sum()
    near = similarity.astype('d') ** 4 * prior
    norm = near.sum(1)
    missing = norm == 0
    near[missing] = prior
    near /= near.sum(1, keepdims=True)
    np.testing.assert_allclose(near.sum(1), 1.0, atol=1.0e-10)
    return prior, near, missing


def predict(G, weights, perm, y, candidates, donor_sim, partner, q_candidate, q_donor):
    # Conditional comparisons only see one proposed pair and the eligible history.
    omega, alpha, cold = normalize(weights[:, 0], donor_sim)
    rho, beta, unsupported = normalize(weights[:, 1], donor_sim)
    assert candidates.shape[1] == partner.max() + 1
    result = np.zeros((len(q_candidate), 2, len(TYPES)), dtype='d')
    real = np.vstack([y, perm])
    for n, (groups, rows) in G.items():
        # Bound workspace even for very large historical panels.
        per = max(1, 240000 // max(1, n * len(candidates)))
        for offset in range(0, len(groups), per):
            cols = groups[offset : offset + per]
            bucket = rows[offset : offset + per]
            matrix = candidates[:, partner[bucket]].astype('d')
            assert matrix.shape == (len(candidates), len(cols), n)
            support = matrix.mean(-1)[q_candidate]
            result[:, 0, 3] += (support * beta[np.ix_(q_donor, cols)]).sum(1)
            result[:, 1, 3] += support @ rho[cols]
            selected = omega[cols] > 0
            if not np.any(selected):
                continue
            cols = cols[selected]
            matrix = matrix[:, selected]
            labels = real[:, bucket[selected]].astype('d')
            a = labels.sum(-1, keepdims=True)
            c = labels / a - (1.0 - labels) / (n - a)
            u = (rankdata(matrix, axis=-1, method='average') - 0.5) / n
            contrast = np.einsum('cen,len->cel', u, c, optimize=False)
            focused = np.einsum('cen,en->ce', u**3, c[0], optimize=False)
            plain = np.einsum('cen,en->ce', matrix, c[0], optimize=False)
            table = np.concatenate(
                (contrast[:, :, :1], focused[:, :, None], plain[:, :, None], contrast[:, :, 1:]), axis=-1
            )
            broad = np.einsum('cel,e->cl', table, omega[cols], optimize=False)
            local = np.einsum('jel,je->jl', table[q_candidate], alpha[np.ix_(q_donor, cols)], optimize=False)
            result[:, :, :3] += np.stack([local[:, :3], broad[q_candidate, :3]], axis=1)
            result[:, :, 4:] += np.stack([local[:, 3:], broad[q_candidate, 3:]], axis=1)
    null = cold[q_donor]
    result[null, 0, :3] = result[null, 1, :3]
    result[null, 0, 4:] = result[null, 1, 4:]
    no = unsupported[q_donor]
    result[no, 0, 3] = result[no, 1, 3]
    assert np.isfinite(result).all() and np.max(abs(result)) < 1.0001
    # For a given ranking axis the broad control cancels when its input remains fixed.
    ess = 1.0 / np.sum(alpha[q_donor] ** 2, axis=1)
    diag = dict(
        empty=int(null.sum()),
        unsupported=int(no.sum()),
        effective_mean=float(ess.mean()),
        effective_min=float(ess.min()),
        peak=float(alpha[q_donor].max(1).mean()),
    )
    return result, diag


def fit(chem, bio, d, p, qd, qp, y, sd, cell):
    assert len(chem) == len(bio) == 2
    values = []
    audit = {}
    state = {}
    for ix, (axis, bank, other, query, opposite, own, alternate) in enumerate(
        (('protein', p, d, qp, qd, bio, chem), ('drug', d, p, qd, qp, chem, bio))
    ):
        assert axis == ROUTES[ix]
        groups, weights, perm = donor(bank, y, (sd, cell, ix))
        state[axis + '_weights'] = weights
        state[axis + '_shuffle'] = np.packbits(perm, axis=1)
        mixed = weights[:, 0] > 0
        degree = np.bincount(bank)
        pos = np.bincount(bank, weights=y).astype('i8')
        audit[axis + '_panels'] = len(degree)
        audit[axis + '_mixed'] = int(mixed.sum())
        audit[axis + '_used'] = int(degree[mixed].sum())
        audit[axis + '_comparisons'] = int((pos * (degree - pos)).sum())
        audit[axis + '_shuffle_changed'] = float((perm != y).mean())
        for name, source, comparison in zip(POLICY, own, alternate, strict=True):
            pred, diag = predict(groups, weights, perm, y, comparison, source, other, opposite, query)
            values.append(pred.reshape(len(query), -1))
            audit.update({f'{axis}_{name}_{k}': v for k, v in diag.items()})
    pred = np.column_stack(values)
    assert pred.shape == (len(qd), len(FORECASTS))
    return pred, state, audit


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
    chem = v.similarity(VIEWS, 'chemical', dq, dx)
    bio = v.similarity(VIEWS, 'protein', tq, tx)
    result, state, diag = fit(chem, bio, d, p, qd, qp, y, sd, cell)
    np.testing.assert_array_equal(j, b.array(score)['query'])
    # Store the narrow rank model. Predictor geometry remains in the bound view bank.
    state.update(drugs=dx, proteins=tx, compound=d.astype('i4'), receptor=p.astype('i4'), signs=np.packbits(y))
    sig = {k: b.digest(w) for k, w in state.items()}
    if not model.exists():
        b.save(model, **state)
    assert sig == {k: b.digest(w) for k, w in b.array(model).items()}
    b.save(issued, query=j, score=result)
    record = dict(
        spec=spec,
        state=sig,
        diagnostic=diag,
        score=b.digest(result),
        issued=b.sha(issued),
        model=b.sha(model),
        size=model.stat().st_size,
        held_outcomes=False,
    )
    if not receipt.exists():
        b.write(receipt, record)
    assert b.get(receipt) == record
    b.log('Fitted', sd, cell, len(i), len(j), len(FORECASTS), round(time.monotonic() - start, 3))
    return b.sha(receipt)


def diagnostic():
    rng = np.random.default_rng(76)
    panels = np.repeat(np.arange(7), [5, 2, 5, 3, 4, 1, 6])
    partner = np.arange(len(panels)) % 6
    y = rng.integers(2, size=len(panels), dtype='i4')
    y[:5] = [0, 1, 1, 0, 1]
    y[5:7] = [0, 1]
    y[7:12] = 1
    y[12:15] = 0
    queries = rng.integers(5, size=(13, 6)) / 4.0
    probes = rng.integers(4, size=(5, 7)) / 3.0
    probes[0] = 0.0
    points, keys = np.indices((len(queries), len(probes)))
    points, keys = points.ravel(), keys.ravel()
    G, w, perm = donor(panels, y, (18, 0, 0))
    one = lambda qa, qb: predict(G, w, perm, y, queries, probes, partner, qa, qb)[0]
    res = one(points, keys)
    np.testing.assert_allclose(res[[2, 18, 18]], one(points[[2, 18, 18]], keys[[2, 18, 18]]), atol=1.0e-12)
    np.testing.assert_allclose(res[[21]], one(points[[21]], keys[[21]]), atol=1.0e-12)
    np.testing.assert_allclose(res[keys == 0, 0], res[keys == 0, 1], atol=1.0e-12)
    for ind, labels in enumerate([y, *perm]):
        mat = []
        for g in range(len(w)):
            ix = panels == g
            if np.any(labels[ix]) and not np.all(labels[ix]):
                pos = queries[:, partner[ix & (labels == 1)]]
                neg = queries[:, partner[ix & (labels == 0)]]
                vote = 0.5 * np.sign(pos[:, :, None] - neg[:, None, :]).mean((1, 2))
            else:
                vote = np.zeros(len(queries))
            mat.append(vote)
        base, local, _ = normalize(w[:, 0], probes)
        mat = np.column_stack(mat)
        which = 0 if ind == 0 else ind + 3
        np.testing.assert_allclose(res[:, 0, which], (mat[points] * local[keys]).sum(1), atol=1.0e-12)
        np.testing.assert_allclose(res[:, 1, which], mat[points] @ base, atol=1.0e-12)
    g, w2, perm = donor(panels, 1 - y, (18, 0, 0))
    inverted = predict(g, w2, perm, 1 - y, queries, probes, partner, points, keys)[0]
    np.testing.assert_allclose(res[:, :, 3], inverted[:, :, 3], atol=1.0e-12)
    np.testing.assert_allclose(res[:, :, :3], -inverted[:, :, :3], atol=1.0e-12)
    np.testing.assert_allclose(res[:, :, 4:], -inverted[:, :, 4:], atol=1.0e-12)
    print(
        'Verified explicit wins, ties, inversions, all eight assignments, support, duplicate and singleton invariance.',
        flush=True,
    )


def run(tag, series, fit_pin, workers):
    global OUT, SCRATCH, MODEL, TMP, PRIOR, VIEWS, DATA, SIGN
    assert __debug__ and 'F5_REVIEW' not in os.environ and series.isalnum() and 1 <= workers <= b.THREADS
    MODEL, TMP = s.paths(tag, 'shrinkA')
    assert b.sha(MODEL / 'issued.json') == fit_pin
    PRIOR = b.get(MODEL / 'issued.json')
    assert not PRIOR['reviewed'] and PRIOR['cohort'] == tag and len(PRIOR['files']) == 96
    assert PRIOR['design'] == b.sha(MODEL / 'design.json')
    spec = b.get(MODEL / 'design.json')
    assert spec['code'] == b.sha(Path(h.__file__)) and spec['forecasts'] == list(h.FORECASTS)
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
        plan=b.sha(Path(__file__).with_name('VOTES.md')),
        fit=fit_pin,
        forecasts=list(FORECASTS),
        draws=NULLS,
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
    ap.add_argument('--series', default='votesA')
    ap.add_argument('--workers', default=b.THREADS, type=int)
    ap.add_argument('--test', action='store_true')
    opt = ap.parse_args()
    with threadpool_limits(1):
        import test_votes22

        diagnostic()
        test_votes22.run()
        if not opt.test:
            run(opt.tag, opt.series, opt.source, opt.workers)
