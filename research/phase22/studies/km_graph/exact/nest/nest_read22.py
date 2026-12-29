"""Restore every doubly omitted calibration and score only the locked development forecasts."""

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import csv, os, multiprocessing as mp
import numpy as np
import nest22 as z
import votes_read22 as parent
from votes_read22 import b, s, t, f, m, core, COLUMNS

BASE = ['anchor', 'add_rank', 'add_protein_support', 'add_increment_projected']
EFFECTS = list(z.ARMS) + ['shuffle', 'lift', 'assignment', 'response_rank', 'response_shape', 'frequency']
RAW = [head + '_' + name for head in ('mix', 'linear', 'boost') for name in EFFECTS]
WATCH = BASE + RAW + ['add_' + name for name in RAW]
PRIMARY = 'add_mix_lift'
REF = [
    'anchor',
    'add_protein_support',
    'add_mix_response',
    'add_mix_history',
    PRIMARY,
    'mix_history',
    'mix_response',
    'mix_shuffle',
]
PARTITIONS = [
    ('add_protein_support', 'anchor'),
    ('add_mix_protein', 'add_protein_support'),
    ('add_mix_exposure', 'add_protein_support'),
    ('add_mix_response', 'add_mix_history'),
    ('mix_response', 'mix_history'),
    ('mix_ordinal', 'mix_history'),
    ('mix_response', 'mix_shuffle'),
    ('mix_exposure', 'mix_history'),
    ('mix_history', 'mix_response'),
    *[('add_' + name, 'anchor') for name in RAW],
]
FLIPS = ['add_protein_support', 'add_rank', 'add_increment_projected'] + ['add_' + name for name in RAW]
assert len(WATCH) == len(set(WATCH)) and set(REF) <= set(WATCH)
assert all({a, h} <= set(WATCH) for a, h in PARTITIONS)


def extend(values, origin, keys):
    out = {name: origin[:, keys.index(name)] for name in BASE}
    out.update(dict(zip(z.FORECASTS, values.T, strict=True)))
    for name in z.ARMS:
        out['mix_' + name] = 0.5 * (out['boost_' + name] + out['linear_' + name])
    for h in ('mix_', 'boost_', 'linear_'):
        out[h + 'shuffle'] = 0.5 * (out[h + 'shuffle0'] + out[h + 'shuffle1'])
        for key, one, other in [
            ('lift', 'response', 'history'),
            ('assignment', 'response', 'shuffle'),
            ('response_rank', 'ordinal', 'history'),
            ('response_shape', 'response', 'ordinal'),
            ('frequency', 'history', 'exposure'),
        ]:
            out[h + key] = out[h + one] - out[h + other]
        np.testing.assert_allclose(out[h + 'lift'], out[h + 'response_rank'] + out[h + 'response_shape'], atol=1.0e-12)
    for k in RAW:
        out['add_' + k] = out['anchor'] + 0.25 * out[k]
    for key in EFFECTS:
        np.testing.assert_allclose(
            out['add_mix_' + key], 0.5 * (out['add_linear_' + key] + out['add_boost_' + key]), atol=1.0e-12
        )
    issued = {name: out[name] for name in WATCH}
    for name in f.NAMES[-7:]:
        issued[name] = origin[:, keys.index(name)]
    return issued


def gather(tag, series, pin, source, report):
    home, tmp = s.paths(tag, series)
    assert b.sha(home / 'issued.json') == pin
    lock = b.get(home / 'issued.json')
    assert lock['cohort'] == tag and not lock['reviewed'] and len(lock['files']) == 96
    assert b.sha(home / 'design.json') == lock['design']
    spec = b.get(home / 'design.json')
    assert spec['code'] == b.sha(Path(z.__file__)) and spec['plan'] == b.sha(Path(z.__file__).with_name('NEST.md'))
    assert spec['forecasts'] == list(z.FORECASTS) and spec['axes'] == z.a.AXES[tag]
    assert spec['policy'] == 'development' and spec['fit'] == source
    assert spec['training'] == dict(
        steps=z.STEPS, seed=z.SEED, ridge=z.h.REG, lightgbm=z.lgb.__version__, arms=list(z.ARMS)
    )
    archive = t.ROOT / 'votesReadA' / tag
    assert b.sha(archive / 'verified.json') == report
    receipt = b.get(archive / 'verified.json')
    assert (
        receipt['tag'] == tag and receipt['source'] == source and b.sha(archive / 'issuance.json') == receipt['locked']
    )
    origin = b.get(archive / 'issuance.json')
    assert origin['models'] == source and origin['code'] == b.sha(Path(parent.__file__))
    prior, old, keys, _ = parent.gather(tag, 'votesA', source, origin['source'], origin['report'])
    assert origin['methods'] == keys and origin['scores'] == {str(sd): b.digest(q[1]) for sd, q in old.items()}
    earlier = s.paths(tag, 'votesA')[0]
    assert b.sha(earlier / 'issued.json') == source
    coeff = b.get(earlier / 'issued.json')
    scores = {}
    names = None
    audit = []
    for sd, (fold, table) in old.items():
        x = np.full((len(fold), len(z.FORECASTS)), np.nan)
        count = np.zeros(len(fold), 'i4')
        for cell in range(16):
            i, j = b.cut(fold, cell)
            stem = f'{sd}_{cell:02d}'
            record = home / 'fits' / (stem + '.json')
            assert b.sha(record) == lock['files'][stem]
            data = b.get(record)
            ctrl = data['spec']
            assert ctrl['sd'] == sd and ctrl['cell'] == cell and ctrl['design'] == lock['design']
            assert ctrl['train'] == b.digest(i) and ctrl['held'] == b.digest(j)
            previous = earlier / 'fits' / (stem + '.json')
            assert ctrl['prior'] == coeff['files'][stem] == b.sha(previous)
            signed = b.get(previous)
            assert ctrl['training_labels'] == signed['spec']['training_labels']
            assert len(data['panels']) == 10 and data['panels'][-1]['ordinal'] == signed['score']
            assert sum(item['apply'] for item in data['panels'][:-1]) == len(i)
            assert data['widths'] == dict(zip(z.ARMS, (4, 48, 80, 96, 112, 112, 112), strict=True))
            model = record.with_suffix('.npz')
            assert not data['held_outcomes'] and b.sha(model) == data['model'] and model.stat().st_size == data['size']
            assert data['state'] == {k: b.digest(w) for k, w in b.array(model).items()}
            assert len(data['state']) == len(z.ARMS) * 4
            path = tmp / (stem + '.npz')
            assert b.sha(path) == data['issued']
            values = b.array(path)
            np.testing.assert_array_equal(values['query'], j)
            assert values['score'].shape == (len(j), len(z.FORECASTS)) and b.digest(values['score']) == data['score']
            x[j] = values['score']
            count[j] += 1
            history = data['panels'][:-1]
            scope = {}
            for axis, stat in zip(('drug', 'protein'), data['groups'], strict=True):
                scope[axis + '_mixed'] = stat['mixed']
                scope[axis + '_pairs'] = stat['pairs']
            audit.append(
                dict(
                    seed=sd,
                    cell=cell,
                    receiving=len(j),
                    training=len(i),
                    bytes=data['size'],
                    inside=len(history),
                    source_min=min(v['fit'] for v in history),
                    source_max=max(v['fit'] for v in history),
                    recovered=sum(v['apply'] for v in history),
                    **scope,
                )
            )
        assert np.all(count == 1) and np.isfinite(x).all()
        predictions = extend(x, table, keys)
        assert names is None or names == list(predictions)
        names = list(predictions)
        scores[sd] = fold, np.column_stack(list(predictions.values()))
    return prior, scores, names, audit


def contrast_inventory(y, drug, protein, scores, sd, cell, point):
    # Count actual ordered positive-other pair corrections and losses. Partition the
    # global concordance into comparisons sharing each partner and those sharing neither.
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    left = np.repeat(pos, len(neg))
    right = np.tile(neg, len(pos))
    base = KEYS.index('anchor')
    ref = np.sign(scores[left, base] - scores[right, base]).astype('i4') + 1
    d = drug[left] == drug[right]
    p = protein[left] == protein[right]
    assert not (d & p).any()
    label = d.astype('i4') + 2 * p.astype('i4')
    odds = label * 9 + ref * 3 + 1
    assert len(left) > 0
    counts = np.bincount(label, minlength=3)
    entries = []
    for name in FLIPS:
        slot = KEYS.index(name)
        code = np.sign(scores[left, slot] - scores[right, slot]).astype('i4') + odds
        cells = np.bincount(code, minlength=27).reshape(3, 3, 3)
        np.testing.assert_array_equal(cells.sum(axis=(1, 2)), counts)
        plus = cells[:, 0, 2] + 0.5 * (cells[:, 0, 1] + cells[:, 1, 2])
        minus = cells[:, 2, 0] + 0.5 * (cells[:, 2, 1] + cells[:, 1, 0])
        net = plus - minus
        assert len(left) == sum(counts)
        np.testing.assert_allclose(sum(net) / len(left), point[slot, 0] - point[base, 0], atol=1.0e-11)
        for k, axis in enumerate(('neither', 'drug', 'protein')):
            if k > 0:
                col = 2 * k + 1
                np.testing.assert_allclose(net[k] / counts[k], point[slot, col] - point[base, col], atol=1.0e-11)
            entries.append(
                dict(
                    seed=sd,
                    cell=cell,
                    method=name,
                    scope=axis,
                    all_pairs=len(left),
                    eligible=int(counts[k]),
                    corrected=plus[k],
                    lost=minus[k],
                    ties_involved=int(cells[k, 0, 1] + cells[k, 1, 0] + cells[k, 1, 2] + cells[k, 2, 1]),
                    pooled_share=net[k] / len(left),
                    delta=net[k] / counts[k] if counts[k] else 0.0,
                )
            )
    joint = []
    for paired in [('mix_response', 'mix_history'), ('mix_ordinal', 'mix_history'), ('mix_response', 'mix_shuffle')]:

        def votes(key):
            ix = KEYS.index(paired[key])
            return np.sign(scores[left, ix] - scores[right, ix]).astype('i4') + 1

        indices = label * 27 + votes(0) * 9 + votes(1) * 3 + ref
        grid = np.bincount(indices, minlength=81).reshape(3, 3, 3, 3)
        np.testing.assert_array_equal(grid.sum((1, 2, 3)), counts)
        joint.append(grid)
    return entries, np.stack(joint)


def overlap(stacked):
    total = np.sum(np.stack(stacked), axis=0)
    assert total.shape == (3, 3, 3, 3, 3)
    out = []
    for w, mode in enumerate(('response_history', 'ordinal_history', 'response_shuffle')):
        for k, scope in enumerate(('neither', 'drug', 'protein')):
            for a, rank in enumerate(('wrong', 'tie', 'correct')):
                for level, graph in enumerate(('wrong', 'tie', 'correct')):
                    counts = total[w, k, a, level]
                    out.append(
                        dict(
                            mode=mode,
                            scope=scope,
                            left=rank,
                            right=graph,
                            pairs=int(counts.sum()),
                            anchor_wrong=int(counts[0]),
                            anchor_tie=int(counts[1]),
                            anchor_correct=int(counts[2]),
                        )
                    )
    return out


def rolldown(entries, means):
    rows = []
    for name in FLIPS:
        contributions = []
        for scope in ('neither', 'drug', 'protein'):
            select = [q for q in entries if q['method'] == name and q['scope'] == scope]
            assert len(select) == 96
            aggregate = {
                k: sum(q[k] for q in select) for k in ('all_pairs', 'eligible', 'corrected', 'lost', 'ties_involved')
            }
            share = np.mean([q['pooled_share'] for q in select])
            contributions.append(share)
            rates = [q['delta'] for q in select]
            rows.append(
                dict(
                    method=name,
                    scope=scope,
                    **aggregate,
                    cell_average=np.mean(rates),
                    pooled_share=share,
                    cells_positive=sum(int(v > 0) for v in rates),
                    cells_negative=sum(int(v < 0) for v in rates),
                )
            )
        np.testing.assert_allclose(
            sum(contributions), means[KEYS.index(name), 0] - means[KEYS.index('anchor'), 0], atol=1.0e-11
        )
    return rows


def role(task):
    sd, cell = task
    data = f.DATA[sd]
    fold, x = f.SCORES[sd]
    np.testing.assert_array_equal(fold, data['fold'])
    i, j = b.cut(fold, cell)
    b.disjoint(data, i, j)
    stem = f'{sd}_{cell:02d}'
    card = b.get(ROOT / 'fits' / (stem + '.json'))
    fit = b.array(ROOT / 'fits' / (stem + '.npz'))
    labels = data['y'][i].astype('i4')
    assert card['spec']['training_labels'] == b.digest(labels)
    fields, target, proof = z.nested(data, i, j, sd, cell)
    assert proof == card['panels']
    assert card['fields'] == {k: b.digest(v) for k, v in fields.items()}
    assert card['groups'] == z.bridge.loss.Loss(labels, *z.cells(data, i)).counts
    out = {}
    for arm in z.ARMS:
        linear, boost = z.restore(target[arm], fit, arm)
        out['linear_' + arm] = linear
        out['boost_' + arm] = boost
        for key in ('linear_' + arm, 'boost_' + arm):
            np.testing.assert_allclose(out[key], x[j, KEYS.index(key)], rtol=1.0e-10, atol=1.0e-11)
    restored = np.column_stack([out[k] for k in z.FORECASTS])
    assert card['score'] == b.digest(restored)
    result = m.coldmetric.stats(data['y'][j], x[j], data['drug'][j], data['t'][j])
    trace, joint = contrast_inventory(data['y'][j], data['drug'][j], data['t'][j], x[j], sd, cell, result)
    return f.worker(task), result, trace, joint


def audit(tag, series, pin, source, report, target):
    global ROOT, KEYS, VIEWS
    assert __debug__ and series.isalnum() and target.isalnum() and 'F5_REVIEW' not in os.environ
    ROOT = s.paths(tag, series)[0]
    prior, f.SCORES, keys, details = gather(tag, series, pin, source, report)
    KEYS = keys
    path = t.ROOT / target / tag
    path.mkdir(parents=True, exist_ok=True)
    note = dict(
        tag=tag,
        series=series,
        code=b.sha(Path(__file__)),
        models=pin,
        source=source,
        report=report,
        methods=keys,
        scores={str(sd): b.digest(x[1]) for sd, x in f.SCORES.items()},
    )
    lock = path / 'issuance.json'
    if not lock.exists():
        b.write(lock, note)
    assert b.get(lock) == note
    b.log('Issued', tag, b.sha(lock))
    z.VIEWS, digest = b.views(tag, z.a.DRUG + z.q.m.VARS + ('linked',))
    VIEWS = z.VIEWS
    assert digest == z.a.AXES[tag]
    f.DATA = {sd: b.pack(tag, sd) for sd in b.SEEDS}
    with ProcessPoolExecutor(max_workers=min(20, b.THREADS), mp_context=mp.get_context('fork')) as pool:
        replies = list(pool.map(role, [(sd, j) for sd in b.SEEDS for j in range(16)]))
    vals = []
    results = {}
    events = []
    relations = []
    for (_, _, records), score, trace, joint in replies:
        relations.append(joint)
        events.extend(trace)
        vals.append(score)
        for name, v in records.items():
            results.setdefault(name, []).append(v)
    assert len(results) == prior['summary']['distinct_cycles']
    assert sum(map(len, results.values())) == prior['summary']['complete_cycles']
    terms = np.stack(vals)
    assert terms.shape == (96, len(keys), 6) and np.isfinite(terms).all()
    data = {sd: (f.DATA[sd], {k: f.SCORES[sd][1][:, keys.index(k)] for k in WATCH}) for sd in b.SEEDS}
    files = b.evaluate(tag, data, path, 'nested_transport', REF, ())
    support, tables = core.pooled(data, WATCH, REF, path)
    means = terms.mean(0)
    with (path / 'summary.tsv').open() as fp:
        for row in csv.DictReader(fp, delimiter='\t'):
            np.testing.assert_allclose([float(row[k]) for k in COLUMNS], means[keys.index(row['method'])], atol=1.0e-10)
    summary = t.ROOT / 'votesReadA' / tag / 'summary.tsv'
    assert b.sha(summary) == b.get(summary.with_name('verified.json'))['files']['summary.tsv']
    with summary.open() as fp:
        old = {x['method']: x for x in csv.DictReader(fp, delimiter='\t')}
    for key in BASE:
        np.testing.assert_allclose([float(old[key][k]) for k in COLUMNS], means[keys.index(key)], atol=1.0e-10)
    parent.parent.PARTITIONS = PARTITIONS
    tables['partitions'], tables['stability'] = parent.parent.partition_effects(terms, keys)
    m.WATCH = WATCH
    tables.update(
        concordance=overlap(relations),
        reversals=rolldown(events, means),
        eligibility=details,
        placement=m.compare_cycles(results, f.DATA[b.SEEDS[0]], keys),
    )
    for key, rows in tables.items():
        dest = path / (key + '.tsv')
        b.table(dest, rows)
        files[dest.name] = b.sha(dest)
    proof = dict(
        tag=tag,
        policy='development',
        cells=96,
        locked=b.sha(lock),
        source=pin,
        files=files,
        methods=len(keys),
        inner=9,
        panels=len(z.ARMS),
        channels=len(z.FORECASTS),
        cycles=len(results),
        pooled_support=support,
        match=b.sha(summary),
        weights_bytes=sum(row['bytes'] for row in details),
        replayed=96,
    )
    receipt = path / 'verified.json'
    b.write(receipt, proof)
    b.log('Closed', tag, b.sha(receipt))
