"""Assessment-only checks of pair interactions after conditioning on both observed totals."""

from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from pathlib import Path
import argparse, os
import numpy as np
from threadpoolctl import threadpool_limits
import bridge_train22 as t
import cycle_constraints22 as fixed

b = t.b
ARMS = {
    'anchor': 'anchor',
    'balanced': 'aligned__balanced',
    'binary': 'aligned__binary',
    'support': 'support__balanced',
    'global': 'global__balanced',
    'average_cost': 'constrained_mean__balanced',
    'maximal': 'maximal__balanced',
    'complete': 'complete__balanced',
    'enhanced': 'add_complete__balanced__0.25',
}
EARLY = {
    'relative_changes': 'relative__swapped__balanced',
    'relative_chemical': 'relative__chemical__binary',
    'relative_protein': 'relative__protein__binary',
    'relative_direct': 'relative__direct__balanced',
    'static': 'static__all__balanced',
    'static_changes': 'static__swapped__balanced',
}
CAP = 20000


def moves(d, t, y, record_id):
    valid, stats = fixed.possible(d, t, y)
    a, b = fixed.incidence(d, t)
    edges = {}
    labels = {}
    used = set()
    for h in np.flatnonzero(valid):
        u, v = (int(a[h]), int(b[h])) if y[h] else (int(b[h]), int(a[h]))
        edges.setdefault(u, []).append(v)
        assert (u, v) not in labels
        labels[u, v] = int(h)
    for v in edges.values():
        v.sort()
    # Canonical start at the smallest ligand. Protein vertices always have higher identifiers.
    rings = []
    incomplete = False
    traversal = 0
    for start in np.unique(a[valid]):
        stack = [(int(start), (), frozenset((int(start),)))]
        while stack and len(rings) <= CAP:
            node, indices, seen = stack.pop()
            for other in edges[node]:
                link = indices + (labels[node, other],)
                if other == start:
                    assert len(link) >= 4 and not len(link) % 2
                    assert np.array_equal(y[list(link)], np.arange(len(link)) % 2 == 0)
                    key = tuple(sorted(int(record_id[i]) for i in link))
                    assert key not in used
                    rings.append((key, np.asarray(link, dtype=int)))
                    used.add(key)
                elif other > start and other not in seen:
                    stack.append((other, link, seen | frozenset((other,))))
            traversal += 1
            if len(rings) > CAP or traversal > 200000:
                incomplete = True
                break
        if incomplete:
            break
    if not incomplete:
        assert {int(i) for k, ids in rings for i in ids} == set(np.flatnonzero(valid))
    return valid, stats, rings, incomplete


def verify_differences(d, t, margin, scores):
    pos = margin > 0
    neg = margin < 0
    assert pos.sum() == neg.sum() and pos.any()
    for field in (d, t):
        np.testing.assert_array_equal(np.sort(field[pos]), np.sort(field[neg]))
    delta = (margin @ scores) / int(pos.sum())
    assert np.max(np.abs(delta)) < 1e8
    # An arbitrary additive nuisance has zero contrast with the alternative.
    addition = (np.sin(d) + np.cos(t))[:, None]
    np.testing.assert_allclose(margin @ (scores + addition) / int(pos.sum()), delta, atol=1.0e-9, rtol=1.0e-10)
    return delta


def diagnostic():
    d = np.array([0, 0, 1, 1, 2, 2])
    p = np.array([0, 1, 1, 2, 2, 0])
    y = np.array([1, 0, 1, 0, 1, 0], int)
    eligible, stats, rings, limited = moves(d, p, y, np.arange(6))
    assert eligible.all() and len(rings) == 1 and not limited
    np.testing.assert_allclose(verify_differences(d, p, 2 * y - 1, np.c_[d, p, y]), np.array([0, 0, 1]))
    d, p = np.indices((2, 4))
    y = np.array([1, 1, 0, 0, 0, 0, 1, 1], int)
    eligible, stats, rings, limited = moves(d.ravel(), p.ravel(), y, np.arange(len(y)))
    assert eligible.all() and len(rings) == 4 and not limited
    assert all(len(i) == 4 for k, i in rings)
    eligible, stats, rings, limited = moves(d.ravel(), p.ravel(), np.ones(len(y), int), np.arange(len(y)))
    assert not eligible.any() and not rings and not limited
    print('Synthetic conditional-margin checks passed.', flush=True)


def load(tag, series, pin):
    folder = t.ROOT / series / tag
    assert b.sha(folder / 'verified.json') == pin
    card = b.get(folder / 'verified.json')
    assert card['tag'] == tag and card['policy'] == 'development' and card['locked'] == b.sha(folder / 'issued.json')
    assert b.sha(folder / 'forecasts.npz') == card['files']['forecasts.npz']
    spec = b.get(folder / 'issued.json')
    raw = b.array(folder / 'forecasts.npz')
    assert raw['names'].tolist() == spec['arms']
    for sd in b.SEEDS:
        assert b.digest(raw[str(sd)]) == spec['responses'][str(sd)]
    return raw


def locked_scores(tag, pin, credit):
    before = load(tag, 'measureA', pin)
    after = load(tag, 'cycleMeasureA', credit)
    latest = after['names'].tolist()
    early = before['names'].tolist()
    all_scores = {}
    for sd in b.SEEDS:
        stage = before[str(sd)]
        primary = after[str(sd)]
        np.testing.assert_array_equal(before['fold' + str(sd)], after['fold' + str(sd)])
        for old, new in [('anchor', 'anchor'), ('relative__all__balanced', 'aligned__balanced')]:
            np.testing.assert_array_equal(stage[:, early.index(old)], primary[:, latest.index(new)])
        select = np.column_stack(
            [*[primary[:, latest.index(k)] for k in ARMS.values()], *[stage[:, early.index(k)] for k in EARLY.values()]]
        )
        assert np.isfinite(select).all()
        all_scores[sd] = before['fold' + str(sd)], select
    return all_scores


def add_values(container, key, delta, weight):
    n = len(delta)
    if key not in container:
        container[key] = [0, 0, np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)]
    v = container[key]
    v[0] += 1
    v[1] += weight
    v[2] += weight * delta
    v[3] += weight * (delta > 1.0e-10)
    v[4] += weight * (np.abs(delta) <= 1.0e-10)
    v[5] += weight * (delta < -1.0e-10)


def summary(stats, names, assn):
    for treatment, (events, mass, margin, won, tie, lost) in stats.items():
        assert np.allclose(won + tie + lost, mass)
        for j, k in enumerate(names):
            yield dict(
                assignment=assn,
                condition=treatment,
                arm=k,
                events=events,
                weight=mass,
                margin=margin[j] / mass,
                positive=won[j] / mass,
                tied=tie[j] / mass,
                negative=lost[j] / mass,
                concordance=(won[j] + 0.5 * tie[j]) / mass,
            )


def run(tag, pin, credit, output):
    assert tag in t.v.AXES and os.environ.get('F5_REVIEW') is None and __debug__ and output.isalnum()
    diagnostic()
    folder = t.ROOT / output / tag
    folder.mkdir(exist_ok=True, parents=True)
    inputs = locked_scores(tag, pin, credit)
    names = list(ARMS) + list(EARLY)
    receipt = dict(
        bridge=pin,
        cycle=credit,
        data={str(sd): b.digest(x[1]) for sd, x in inputs.items()},
        code=b.sha(Path(__file__)),
        cohort=tag,
        names=names,
    )
    spec = folder / 'issuance.json'
    if not spec.exists():
        b.write(spec, receipt)
    assert b.get(spec) == receipt
    slices = []
    counts = Counter()
    stats = {}
    one = {}
    pools = {}
    covered = Counter()
    endpoints = [set(), set()]
    totals = []
    incomplete_cells = 0
    for sd in b.SEEDS:
        z = b.pack(tag, sd)
        fold, values = inputs[sd]
        np.testing.assert_array_equal(fold, z['fold'])
        y0 = z['y'].astype('i4')
        history = {}
        for cell in range(16):
            train, test = b.cut(fold, cell)
            b.disjoint(z, train, test)
            y = y0[test]
            d = z['drug'][test]
            receptor = z['t'][test]
            raw = values[test]
            xx = (raw - raw.mean(0)) / np.maximum(raw.std(0), 1.0e-10)
            can, measures, rings, overflow = moves(d, receptor, y, test)
            for j, single in enumerate([d, receptor]):
                endpoints[j].update(single[can].tolist())
            covered.update(test[can].tolist())
            controls, card = fixed.assignments(d, receptor, y, (575301, sd, cell))
            assert all(card[key] == val for key, val in measures.items())
            movements = card['changes']
            info = dict(
                assignment=sd,
                cell=cell,
                **measures,
                maximum=movements['maximal'],
                **{'choice_' + str(h): movements['constrained' + str(h)] for h in range(3)},
                cycles=min(len(rings), CAP),
                complete=int(not overflow),
            )
            slices.append(info)
            if overflow:
                incomplete_cells += 1
            for key0 in ('maximal', 'constrained0', 'constrained1', 'constrained2'):
                alt = controls[key0]
                n = movements[key0]
                if not n:
                    continue
                vector = verify_differences(d, receptor, y - alt, xx)
                for data in [stats, history]:
                    add_values(data, key0, vector, n // 2)
            if overflow:
                continue
            for key, indices in rings:
                cols = xx[indices]
                delta = verify_differences(d[indices], receptor[indices], 2 * y[indices] - 1, cols)
                counts[(sd, len(indices))] += 1
                if key not in pools:
                    pools[key] = [0, np.zeros_like(delta)]
                pools[key][0] += 1
                pools[key][1] += delta
                for data in [stats, history]:
                    add_values(data, 'occurrences', delta, 1)
        totals.extend(summary(history, names, sd))

    distinct = Counter()
    for key, (count, score) in pools.items():
        if count:
            distinct[(len(key), count)] += 1
            add_values(one, 'unique', score / count, 1)
    methods = [*summary(stats, names, 'combined'), *summary(one, names, 'combined'), *totals]
    histogram = [dict(cycle_size=length, repeats=h, distinct=n) for (length, h), n in sorted(distinct.items())]
    if not histogram:
        histogram = [dict(cycle_size=0, repeats=0, distinct=0)]
    eligible = sum(v['eligible'] for v in slices)
    witness = sum(v['maximum'] for v in slices)
    sheet = dict(
        queries=len(y0),
        rows=len(y0) * len(b.SEEDS),
        positive=int(y0.sum()),
        cohorts=len(b.SEEDS),
        rectangles=len(slices),
        mobile_cells=sum(bool(v['eligible']) for v in slices),
        incomplete_cells=incomplete_cells,
        mobile=eligible,
        distinct_mobile=len(covered),
        drugs=len(endpoints[0]),
        receptors=len(endpoints[1]),
        maximal=witness,
        complete_cycles=sum(counts.values()),
        distinct_cycles=len(pools),
    )
    assert sum(covered.values()) == eligible and len(slices) == 96
    assert sum(h * n for (size, h), n in distinct.items()) == sheet['complete_cycles']
    for q in methods:
        if q['arm'] in ('relative_protein', 'relative_chemical'):
            assert q['tied'] == 1, q
    files = {}
    if not methods:
        methods = [
            dict(
                assignment='none',
                condition='none',
                arm='none',
                events=0,
                weight=0,
                margin='na',
                positive='na',
                tied='na',
                negative='na',
                concordance='na',
            )
        ]
    for name, rows in [('support', [sheet]), ('blocks', slices), ('counts', histogram), ('interactions', methods)]:
        dest = folder / (name + '.tsv')
        b.table(dest, rows)
        files[dest.name] = b.sha(dest)
    report = dict(
        policy='development',
        tag=tag,
        inputs=receipt,
        locked=b.sha(spec),
        files=files,
        summary=sheet,
        opening='fixed raw forecasts only',
    )
    b.write(folder / 'verified.json', report)
    b.log('Conditional', tag, sheet)
    b.log('Closed', tag, b.sha(folder / 'verified.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--test', action='store_true')
    parser.add_argument('--output', default='marginA')
    parser.add_argument('--bridge', nargs=2)
    parser.add_argument('--cycle', nargs=2)
    arg = parser.parse_args()
    with threadpool_limits(1):
        if arg.test:
            diagnostic()
        else:
            with ProcessPoolExecutor(max_workers=min(2, b.THREADS)) as pool:
                futures = [
                    pool.submit(run, tag, a, d, arg.output)
                    for tag, a, d in zip(('bindingdb', 'biosnap'), arg.bridge, arg.cycle, strict=True)
                ]
                for task in futures:
                    task.result()
