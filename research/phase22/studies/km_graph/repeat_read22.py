"""Degree-constrained versus global training sensitivity, with motif dependence checks."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse, os, multiprocessing as mp
import numpy as np
from threadpoolctl import threadpool_limits
import focus22 as f
import repeat22 as r

b, t = f.b, f.t
KEYS = ('bindingdb', 'biosnap')
REFERENCE = ('anchor', 'static', 'balanced', 'maximal', 'historical_raw', 'historical_landmark')
METHODS = tuple(r.NAMES) + tuple(f.NAMES)


def locked(tag, series, pin, control):
    # Authenticate the complete forecast packet and source roles before outcome access.
    home, scratch = r.paths(tag, series)
    assert b.sha(home / 'issued.json') == pin
    rec = b.get(home / 'issued.json')
    assert rec['tag'] == tag and not rec['reviewed'] and len(rec['files']) == 96
    assert b.sha(home / 'design.json') == rec['design']
    design = b.get(home / 'design.json')
    assert design['code'] == b.sha(Path(r.__file__)) and design['names'] == list(r.NAMES)
    assert design['protocol'] == b.sha(Path(r.__file__).with_name('REPETITIONS.md'))
    assert design['tag'] == tag and design['landmarks'] == r.a.AXES[tag]
    assert design['global_controls'] == r.GLOBAL and design['vertex_controls'] == r.STRICT
    models = t.ROOT / 'additiveA' / tag / 'issued.json'
    earlier = t.ROOT / r.bridge.SERIES / tag / 'issued.json'
    assert b.sha(models) == design['prior'] and b.sha(earlier) == design['controls']
    additive, degree = b.get(models), b.get(earlier)
    assert not additive['reviewed'] and not degree['reviewed']
    prior, _, panels = f.load(tag, control, design['prior'])
    runs, measures = {}, []
    for sd, (fold, initial) in panels.items():
        scores = np.full((len(fold), len(r.NAMES)), np.nan)
        covered = np.zeros(len(fold), 'i4')
        for cell in range(16):
            stem = f'{sd}_{cell:02d}'
            summary = home / 'fits' / (stem + '.json')
            forecast = scratch / (stem + '.npz')
            assert b.sha(summary) == rec['files'][stem]
            note = b.get(summary)
            assert not note['application_labels'] and note['issued'] == b.sha(forecast)
            i, j = b.cut(fold, cell)
            assert note['spec'] == dict(
                sd=sd,
                cell=cell,
                train=b.digest(i),
                held=b.digest(j),
                source=additive['slots'][stem],
                bridge=degree['jobs'][stem],
                design=rec['design'],
            )
            payload = b.array(forecast)
            assert np.array_equal(payload['query'], j) and b.digest(payload['score']) == note['predicted']
            assert payload['score'].shape == (len(j), len(r.NAMES))
            scores[j] = payload['score']
            covered[j] += 1
            x = note['eligible']
            assert x['rows'] == len(i) and 0 <= x['strict_any'] <= x['eligible']
            assert max(x['strict_changes']) <= x['maximum'] <= x['eligible']
            assert len(x['global_changes']) == r.GLOBAL and len(x['strict_changes']) == r.STRICT
            assert len(note['weights']) == len(r.a.RANDOM) and note['replay'] < 1.0e-6
            measures.append(dict(seed=sd, cell=cell, replay=note['replay'], **x))
        assert np.isfinite(scores).all() and np.all(covered == 1)
        np.testing.assert_array_equal(scores[:, :2], initial[:, [-3, -2]])
        runs[sd] = fold, np.column_stack([scores, initial])
    assert len(measures) == 96
    return prior, runs, measures, design


def changes(cards):
    simple = []
    for card in cards:
        row = {k: v for k, v in card.items() if not isinstance(v, list)}
        for family, k in [('global', 'global_changes'), ('vertex', 'strict_changes')]:
            row[family + '_min'] = min(card[k])
            row[family + '_mean'] = np.mean(card[k])
            row[family + '_max'] = max(card[k])
        simple.append(row)
    options = []
    for family, k in [('global', 'global_changes'), ('vertex', 'strict_changes'), ('maximum', 'maximum')]:
        moves = np.array([x[k] for x in cards]).reshape(len(cards), -1)
        for i, counts in enumerate(moves.T):
            options.append(
                dict(
                    family=family,
                    draw=i,
                    banks=len(cards),
                    rows=sum(x['rows'] for x in cards),
                    eligible=sum(x['eligible'] for x in cards),
                    maximum=sum(x['maximum'] for x in cards),
                    moved=int(counts.sum()),
                    unchanged_banks=int(np.sum(counts == 0)),
                    least=int(np.min(counts)),
                    most=int(np.max(counts)),
                )
            )
    return simple, options


def weights(groups, policy, keep=None):
    if keep is None:
        keep = np.ones(len(groups), bool)
    degrees = Counter(u for index, g in enumerate(groups) if keep[index] for u in g)
    assert len(degrees)
    w = np.asarray([sum(1 / degrees[u] for u in g) if keep[i] else 0 for i, g in enumerate(groups)])
    assert np.isclose(w.sum(), len(degrees))
    return policy, w / w.sum(), len(degrees), 0, 0.0, 0


def pack(groups, policy, rng, count=128):
    # Each draw is a subset with disjoint units. Average the draw weights, never treat draws as new samples.
    contribution = np.zeros(len(groups))
    ns = []
    for _ in range(count):
        seen = set()
        selection = []
        for i in rng.permutation(len(groups)):
            units = groups[i]
            if seen.isdisjoint(units):
                seen.update(units)
                selection.append(i)
        assert len(seen) == sum(len(groups[i]) for i in selection)
        contribution[selection] += 1.0 / len(selection)
        ns.append(len(selection))
    w = contribution / count
    assert np.isclose(w.sum(), 1)
    return policy, w, len(set().union(*groups)), min(ns), np.median(ns), max(ns)


def allocations(keys, z):
    rng = np.random.default_rng(6907531)
    yield 'unweighted', np.full(len(keys), 1 / len(keys)), len(keys), 0, 0.0, 0
    bank = {}
    for typ in ('edge', 'drug', 't', 'dc', 'tc'):
        groups = [frozenset(k) if typ == 'edge' else frozenset(map(int, z[typ][list(k)])) for k in keys]
        bank[typ] = groups
        yield weights(groups, typ)
    tc = bank['tc']
    cover = Counter(i for row in tc for i in row)
    largest = min(cover, key=lambda i: (-cover[i], int(i)))
    keep = np.array([largest not in group for group in tc])
    if keep.any():
        yield 'drop_tc', keep / keep.sum(), len(cover) - 1, 0, 0.0, 0
        yield weights(bank['edge'], 'drop_tc_edge', keep=keep)
    yield pack(bank['edge'], 'pack_edge', rng)
    for left, right, label in [('drug', 't', 'pack_id'), ('dc', 'tc', 'pack_cluster')]:
        conflicts = [
            frozenset([(0, u) for u in a] + [(1, u) for u in h]) for a, h in zip(bank[left], bank[right], strict=True)
        ]
        yield pack(conflicts, label, rng)


def summary(x, keys, z):
    rows, draws = [], []
    for scope, pick in [('four', np.asarray([len(k) == 4 for k in keys])), ('all', np.ones(len(keys), bool))]:
        a = x[pick]
        subgroup = [k for i, k in enumerate(keys) if pick[i]]
        assert len(a) == len(subgroup) and len(a) > 0
        wins = (a > 1.0e-10).astype(float) + 0.5 * (np.abs(a) <= 1.0e-10)
        for policy, w, n, lo, mid, hi in allocations(subgroup, z):
            assert np.all(w >= 0) and np.isclose(w.sum(), 1)
            avg = w @ a
            rate = w @ wins
            if policy in ('unweighted', 'edge', 'pack_cluster'):
                for j, key in enumerate(METHODS):
                    draws.append(dict(scope=scope, weight=policy, method=key, margin=avg[j], concordance=rate[j]))
            for metric, arr in [('margin', avg), ('concordance', rate)]:
                row = dict(
                    scope=scope,
                    weight=policy,
                    cycles=len(a),
                    units=n,
                    kept=int((w > 0).sum()),
                    packed_min=lo,
                    packed_median=mid,
                    packed_max=hi,
                    metric=metric,
                    observed=arr[0],
                    previous=arr[1],
                    maximum=arr[2],
                )
                for key in REFERENCE:
                    row[key] = arr[METHODS.index(key)]
                for key, start, stop in [('global', 3, 3 + r.GLOBAL), ('vertex', 3 + r.GLOBAL, len(r.NAMES))]:
                    dist = arr[start:stop]
                    row[key + '_minimum'] = np.min(dist)
                    row[key + '_mean'] = np.mean(dist)
                    row[key + '_q025'], row[key + '_median'], row[key + '_q975'] = np.quantile(
                        dist, [0.025, 0.5, 0.975]
                    )
                    row[key + '_maximum'] = np.max(dist)
                    row[key + '_ge_observed'] = int(np.sum(dist >= arr[0] - 1.0e-10))
                rows.append(row)
    return rows, draws


def score(key):
    import coldmetric

    sd, cell = key
    z = f.DATA[sd]
    fold, raw = f.SCORES[sd]
    i, j = b.cut(fold, cell)
    assert np.array_equal(fold, z['fold'])
    b.disjoint(z, i, j)
    return coldmetric.stats(z['y'][j], raw[j], z['drug'][j], z['t'][j])


def run(tag, series, pin, control, target):
    assert __debug__ and 'F5_REVIEW' not in os.environ and target.isalnum() and series.isalnum()
    results = t.ROOT / target / tag
    results.mkdir(exist_ok=True, parents=True)
    prior, f.SCORES, cards, design = locked(tag, series, pin, control)
    record = dict(
        tag=tag,
        seal=pin,
        series=series,
        source=design,
        context=control,
        code=b.sha(Path(__file__)),
        focus=b.sha(Path(f.__file__)),
        methods=METHODS,
        scores={str(k): b.digest(v[1]) for k, v in f.SCORES.items()},
    )
    record['methods'] = list(record['methods'])
    receipt = results / 'issuance.json'
    if not receipt.exists():
        b.write(receipt, record)
    assert b.get(receipt) == record
    b.log('Issued', tag, b.sha(receipt))
    f.DATA = {sd: b.pack(tag, sd) for sd in b.SEEDS}
    tasks = [(sd, j) for sd in b.SEEDS for j in range(16)]
    with ProcessPoolExecutor(max_workers=min(20, b.THREADS), mp_context=mp.get_context('fork')) as pool:
        sets = list(pool.map(f.worker, tasks))
        vals = np.stack(list(pool.map(score, tasks)))
    assert vals.shape == (96, len(METHODS), 6)
    np.testing.assert_array_equal(vals[:, :2], vals[:, [-3, -2]])
    assert np.isfinite(vals[:, :, :2]).all()
    means = np.nanmean(vals, 0)
    columns = ('auroc', 'ap', 'within_drug', 'pairs_drug', 'within_protein', 'pairs_protein')
    tab = [dict(method=method, **dict(zip(columns, m, strict=True))) for method, m in zip(METHODS, means, strict=True)]
    pools = {}
    for sd, cell, responses in sets:
        for k, x in responses.items():
            pools.setdefault(k, []).append(x)
    assert sum(map(len, pools.values())) == prior['summary']['complete_cycles']
    assert len(pools) == prior['summary']['distinct_cycles']
    keys = sorted(pools)
    differences = np.stack([np.mean(pools[k], 0) for k in keys])
    np.testing.assert_allclose(differences[:, :2], differences[:, [-3, -2]], atol=1.0e-10)
    assert len([k for k in keys if len(k) == 4]) == {'bindingdb': 649, 'biosnap': 8}[tag]
    rows, draws = summary(differences, keys, f.DATA[b.SEEDS[0]])
    simple, options = changes(cards)
    files = {}
    for key, data in [
        ('sensitivity', rows),
        ('draws', draws),
        ('banks', simple),
        ('exchanges', options),
        ('means', tab),
    ]:
        dest = results / (key + '.tsv')
        b.table(dest, data)
        files[dest.name] = b.sha(dest)
    b.write(
        results / 'verified.json',
        dict(
            tag=tag,
            policy='development',
            locked=b.sha(receipt),
            files=files,
            concentration='unique cycles',
            source=pin,
            cells=96,
            controls={'global': r.GLOBAL, 'strict': r.STRICT},
            packing_draws=128,
            exchanged=sum(x['maximum'] for x in cards),
            eligible=sum(x['eligible'] for x in cards),
            keys=len(keys),
            registrations=sum(map(len, pools.values())),
        ),
    )
    b.log('Closed', tag, b.sha(results / 'verified.json'))


if __name__ == '__main__':
    par = argparse.ArgumentParser()
    par.add_argument('--series', default=r.DESIGN)
    par.add_argument('--repeat', nargs=2, required=True)
    par.add_argument('--control', nargs=2, required=True)
    par.add_argument('--output', default='reviewRepeatA')
    arg = par.parse_args()
    with threadpool_limits(1):
        for tag, pin, control in zip(KEYS, arg.repeat, arg.control, strict=True):
            run(tag, arg.series, pin, control, arg.output)
