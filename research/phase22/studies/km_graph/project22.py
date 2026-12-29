"""Decompose double-cold scores on the candidate rectangles without using labels, then score on development."""

import argparse, os, multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from threadpoolctl import threadpool_limits
import fixed_test22 as fixed
import coldmetric, cluster19, score20

b, t = fixed.b, fixed.t
METHODS = (
    'anchor',
    'balanced',
    'binary',
    'complete',
    'support',
    'global',
    'maximal',
    'average_cost',
    'relative_changes',
    'static',
    'static_changes',
    'relative_chemical',
    'relative_protein',
)
FORM = ('raw', 'rank')
FIELD = ('total', 'additive', 'interaction')
VERSIONS = tuple(k + '__' + m + '__' + p for k in FORM for m in METHODS for p in FIELD) + ('constant',)
REFERENCE = ('anchor', 'balanced', 'complete', 'support', 'static')


def graph(d, t):
    # Collapse repeated raw pairs before identifying cycles. Their weights are retained.
    rows = np.column_stack([d, t])
    pairs, inv, count = np.unique(rows, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    _, left = np.unique(pairs[:, 0], return_inverse=True)
    _, right = np.unique(pairs[:, 1], return_inverse=True)
    left, right = left.ravel(), right.ravel()
    right += left.max() + 1
    n = len(pairs)
    m = int(right.max()) + 1
    comp, _ = connected_components(coo_matrix((np.ones(n), (left, right)), shape=(m, m)), directed=False)
    rank = m - int(comp)
    D = np.zeros((n, m), float)
    D[np.arange(n), left] = 1
    D[np.arange(n), right] = 1
    scale = np.sqrt(count)[:, None]
    Q, s, _ = np.linalg.svd(D * scale, full_matrices=False)
    assert np.sum(s > 1.0e-9) == rank
    Q = Q[:, :rank]
    h = 1.0 - np.sum(Q * Q, axis=1)
    assert np.min(h) > -1.0e-8 and abs(np.sum(h) - (n - rank)) < 1.0e-6
    active = h > 1.0e-9
    assert np.all(h[active] > 1.0e-7)
    card = dict(
        rows=len(d),
        distinct=n,
        chemicals=int(left.max()) + 1,
        proteins=m - int(left.max()) - 1,
        components=int(comp),
        residual_dimensions=n - rank,
        eligible_pairs=int(active.sum()),
        eligible_rows=int(count[active].sum()),
    )
    return (pairs, inv, count, Q, scale, D, active, card)


def project(d, t, y, structure):
    pairs, inv, count, Q, scale, D, active, card = structure
    # y is the matrix of scores only. No measured outcome is available here.
    one = np.zeros((len(pairs), y.shape[1]), float)
    np.add.at(one, inv, y)
    one /= count[:, None]
    repeated = np.max(abs(one[inv] - y), axis=0)
    value = one * scale
    difference = (value - Q @ (Q.T @ value)) / scale
    assert np.max(abs(difference[~active]), initial=0) < 1.0e-7
    difference[~active] = 0
    np.testing.assert_allclose(D.T @ (count[:, None] * difference), 0, atol=1.0e-6)
    residual = difference[inv]
    additive = one[inv] - residual

    def marginal(x):
        _, k, w = np.unique(x, return_inverse=True, return_counts=True)
        k = k.ravel()
        u = np.zeros((len(w), y.shape[1]), float)
        np.add.at(u, k, one[inv])
        return (u / w[:, None])[k]

    power = lambda z: np.sum((z - z.mean(0)) ** 2, axis=0)
    energy = power(one[inv])
    dl, dt = power(marginal(d)), power(marginal(t))
    p, r = power(additive), power(residual)
    a = 0.5 * (dl + p - dt)
    b = 0.5 * (dt + p - dl)
    assert np.min(np.r_[a, b, r]) > -1.0e-6 and max(abs(energy - p - r)) < 1.0e-5
    per = np.array([a, b, r]).T / np.maximum(energy, 1.0e-12)[:, None]
    return np.stack([one[inv], additive, residual], axis=2), per, repeated


def checks():
    d = np.array([0, 0, 1, 1, 2, 2, 3, 3, 3])
    t = np.array([0, 1, 1, 2, 2, 0, 0, 0, 3])
    raw = np.column_stack((d, t, d + t, d * t, np.ones(len(d))))
    parts = graph(d, t)
    z, q, rep = project(d, t, raw, parts)
    assert parts[-1]['eligible_pairs'] == 6 and parts[-1]['residual_dimensions'] == 1 and not np.any(rep)
    np.testing.assert_allclose(z[:, :3, 2], 0, atol=1.0e-10)
    np.testing.assert_allclose(z[:, 3, 2], [1, -1, 1, -1, 1, -1, 0, 0, 0] * np.array([0.5]), atol=1.0e-10)
    np.testing.assert_allclose(q[:4].sum(1), 1, atol=1.0e-8)
    order = np.random.default_rng(443).permutation(len(d))
    d1, t1, x1 = d[order], t[order], raw[order]
    a, b, c = project(d1, t1, x1, graph(d1, t1))
    np.testing.assert_allclose(a, z[order], atol=1.0e-8)
    print('Projection and multiplicity checks passed', flush=True)


def convert(x):
    a = np.std(x, axis=0)
    return (x - x.mean(0)) / np.maximum(a, 1.0e-10)


def worker(key):
    sd, cell = key
    d, t, fold, raw = DATA[sd]
    q = np.flatnonzero(fold == cell)
    designs = graph(d[q], t[q])
    card = designs[-1]
    eligibility = designs[-2][designs[1]]
    values = []
    power = []
    # Some archived rows at the same ordered pair have slightly different
    # scores. Average them before constructing either view. Retain counts
    # as regression and assessment weights and report their initial spread.
    initial = raw[q].copy()
    pre = convert(initial)
    group = designs[1]
    peak = np.zeros(initial.shape[1])
    for j in np.flatnonzero(designs[2] > 1):
        rows = np.flatnonzero(group == j)
        peak = np.maximum(peak, np.ptp(pre[rows], axis=0))
        delta = np.ptp(initial[rows], axis=0)
        if np.any(delta):
            initial[rows] = np.where(delta > 0, initial[rows].mean(0), initial[rows[0]])
    card.update(
        duplicates=int((designs[2] > 1).sum()),
        changed_models=int((peak > 1.0e-10).sum()),
        largest_spread=float(peak.max()),
    )
    card.update({'spread_' + m: float(s) for m, s in zip(METHODS, peak, strict=True)})
    for kind in FORM:
        x = initial
        if kind == 'rank':
            x = rankdata(x, axis=0)
        source = convert(x)
        result, share, rep = project(d[q], t[q], source, designs)
        assert np.max(rep) < 1.0e-8, ('duplicate mismatch', sd, cell, np.max(rep))
        for name in ('relative_chemical', 'relative_protein'):
            assert np.max(abs(result[:, METHODS.index(name), 2])) < 1.0e-8
        power.append(share)
        assert np.isfinite(result).all()
        values.append(np.round(result, 9).reshape(len(q), -1))
    xx = np.column_stack((*values, np.zeros(len(q))))
    assert xx.shape == (len(q), len(VERSIONS))
    return sd, cell, q, eligibility, xx, np.stack(power), card


def before(tag, pin, credit, dest):
    global DATA
    values = fixed.locked_scores(tag, pin, credit)
    path = b.D / (tag + '.npz')
    stamp = b.get(b.ROOT / 'manifest.json')[path.name]
    assert b.sha(path) == stamp['sha256']
    packet = b.array(path, keys=['drug', 't', 'dc', 'tc'] + ['fold' + str(s) for s in b.SEEDS])
    DATA = {}
    cols = [(list(fixed.ARMS) + list(fixed.EARLY)).index(v) for v in METHODS]
    for sd in b.SEEDS:
        fold, raw = values[sd]
        np.testing.assert_array_equal(fold, packet['fold' + str(sd)])
        DATA[sd] = packet['drug'], packet['t'], fold, raw[:, cols]
    jobs = [(sd, j) for sd in b.SEEDS for j in range(16)]
    workers = min(20, b.THREADS)
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('fork')) as pool:
        panels = list(pool.map(worker, jobs, chunksize=1))
    order = sorted(panels, key=lambda z: (z[0], z[1]))
    signs = {
        f'{sd}_{cell}': dict(
            order=b.digest(q), eligible=b.digest(eligible), forecasts=b.digest(xx), power=b.digest(share)
        )
        for sd, cell, q, eligible, xx, share, card in order
    }
    card = dict(
        bridge=pin,
        cycle=credit,
        roster=stamp['sha256'],
        cohort=tag,
        assessment_labels=False,
        code=b.sha(Path(__file__)),
        arms=list(VERSIONS),
        panels=signs,
    )
    issued = dest / 'issuance.json'
    if not issued.exists():
        b.write(issued, card)
    assert card == b.get(issued)
    b.log('Sealed', tag, len(order), len(VERSIONS), b.sha(issued))
    return packet, order, b.sha(issued)


def interaction_summary(context, selected, counts):
    mean = selected.mean(0)
    return [
        dict(
            scope=context,
            geometry=kind,
            method=name,
            cells=counts[0],
            nonconstant=int(counts[1][i, j]),
            chemical=mean[i, j, 0],
            protein=mean[i, j, 1],
            interaction=mean[i, j, 2],
        )
        for i, kind in enumerate(FORM)
        for j, name in enumerate(METHODS)
    ]


def assess(tag, packet, panels):
    z = b.pack(tag, b.SEEDS[0])
    for k in ('drug', 't', 'dc', 'tc'):
        np.testing.assert_array_equal(z[k], packet[k])
    y = z['y']
    full = np.zeros(len(y), 'i4')
    active = np.zeros(len(y), 'i4')
    records = []
    shares = []
    for sd, cell, q, ok, x, p, card in panels:
        np.testing.assert_array_equal(q, np.flatnonzero(packet['fold' + str(sd)] == cell))
        i, _ = b.cut(packet['fold' + str(sd)], cell)
        b.disjoint(z, i, q)
        full[q] += 1
        active[q[ok]] += 1
        records.append(
            dict(assignment=sd, cell=cell, **card, eligible_positive=int(y[q[ok]].sum()), positive=int(y[q].sum()))
        )
        shares.append(p)
    assert np.all(full == len(b.SEEDS))
    variance = np.stack(shares)
    moments = interaction_summary('all', variance, (len(records), (variance.sum(-1) > 0.5).sum(0)))
    metrics = []
    cases = []
    support = []
    for scope in ('all', 'circuit'):
        flux = np.zeros((len(y), len(VERSIONS), 2), 'd')
        rows = []
        identities = set()
        used = []
        seen = 0
        pos = 0
        for sd, cell, q, ok, x, _, _ in panels:
            if scope == 'circuit':
                x = x[ok]
                q = q[ok]
            if not len(q) or len(np.unique(y[q])) < 2:
                continue
            identities.update(q.tolist())
            seen += len(q)
            pos += int(y[q].sum())
            used.append((sd, cell))
            rows.append(coldmetric.curves(y[q], x).T)
            flux[q] += cluster19.influence(y[q], x)
        support.append(
            dict(
                scope=scope,
                cells=len(rows),
                distinct=len(identities),
                total=seen,
                positive=pos,
                ignored_cells=len(records) - len(rows),
                all_appearances=len(y) * len(b.SEEDS),
                eligible_distinct=int((active > 0).sum()),
                eligible_appearances=int(active.sum()),
            )
        )
        if not rows:
            continue
        n = len(rows)
        raw = np.stack(rows)
        means = raw.mean(0)
        flux /= n
        for j, name in enumerate(VERSIONS):
            metrics.append(dict(scope=scope, score=name, rectangles=n, auc=means[j, 0], ap=means[j, 1]))
        for kind in FORM:
            pairs = []
            for arm in METHODS:
                group = kind + '__' + arm + '__'
                pairs.extend([(group + 'total', group + 'additive'), (group + 'interaction', 'constant')])
            for arm in ('anchor', 'balanced', 'complete', 'static'):
                for alt in ('support', 'global', 'average_cost', 'maximal', 'relative_changes', 'static_changes'):
                    pairs.append((f'{kind}__{arm}__interaction', f'{kind}__{alt}__interaction'))
            left = [VERSIONS.index(m) for m, r in pairs]
            right = [VERSIONS.index(r) for m, r in pairs]
            shift = means[left] - means[right]
            width = score20.effect(z, flux[:, left] - flux[:, right])
            outcomes = raw[:, left] - raw[:, right]
            for j, (m, r) in enumerate(pairs):
                rec = dict(scope=scope, score=m, reference=r, rectangles=n)
                for k, key in enumerate(('auc', 'ap')):
                    point = shift[j, k]
                    h = width[j, k]
                    rec.update(
                        {
                            key: point,
                            key + '_lo': point - h,
                            key + '_hi': point + h,
                            key + '_positive': int((outcomes[:, j, k] > 1.0e-10).sum()),
                        }
                    )
                cases.append(rec)
    return dict(variation=moments, support=support, rectangles=records, ranking=metrics, paired=cases)


def run(tag, pin, credit, series):
    assert series.isalnum() and 'F5_REVIEW' not in os.environ and __debug__
    out = t.ROOT / series / tag
    out.mkdir(parents=True, exist_ok=True)
    packet, panels, locked = before(tag, pin, credit, out)
    tables = assess(tag, packet, panels)
    files = {}
    for name, rows in tables.items():
        dest = out / (name + '.tsv')
        b.table(dest, rows)
        files[dest.name] = b.sha(dest)
    note = dict(
        tag=tag, locked=locked, files=files, policy='development', projection='within held rectangles, fixed score'
    )
    b.write(out / 'verified.json', note)
    b.log('Closed', tag, b.sha(out / 'verified.json'))


if __name__ == '__main__':
    args = argparse.ArgumentParser()
    args.add_argument('--test', action='store_true')
    args.add_argument('--bridge', nargs=2)
    args.add_argument('--cycle', nargs=2)
    args.add_argument('--output', default='projectA')
    opt = args.parse_args()
    checks()
    with threadpool_limits(1):
        if not opt.test:
            for tag, pin, credit in zip(('bindingdb', 'biosnap'), opt.bridge, opt.cycle, strict=True):
                run(tag, pin, credit, opt.output)
