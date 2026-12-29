"""Authenticate and replay disjoint donor votes, then evaluate the fixed development contrasts."""

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse, csv, os, multiprocessing as mp
from threadpoolctl import threadpool_limits
import numpy as np
import votes22 as z
import shrink_read22 as parent
from shrink_read22 import b, s, t, f, m, core, COLUMNS

BASE = ['anchor', 'add_increment_projected', 'add_functional']
RAW = ['rank', 'close', 'metric', 'support', 'shuffle', 'overlay', 'rank_near', 'rank_broad']
SENS = ['rank_static', 'rank_relative', 'support_near', 'support_broad']
TERMS = ['rank', 'close', 'metric', 'support', 'shuffle', 'overlay', 'rank_near', 'rank_broad']
DIR = [axis + '_' + k for axis in z.ROUTES for k in TERMS]
COMP = ['add_' + k for k in TERMS + SENS + DIR + list(z.NULL)]
WATCH = BASE + RAW + DIR + SENS + COMP + ['unit_rank']
REF = ['anchor', 'add_increment_projected', 'add_rank', 'add_support', 'add_shuffle', 'rank', 'support']
PARTITIONS = [
    ('add_rank', 'anchor'),
    ('add_rank', 'add_increment_projected'),
    ('add_rank', 'add_support'),
    ('add_rank', 'add_shuffle'),
    ('rank', 'support'),
    ('add_rank_near', 'anchor'),
    ('add_rank_broad', 'anchor'),
    ('add_overlay', 'anchor'),
    ('add_metric', 'anchor'),
    ('add_close', 'anchor'),
    ('add_rank_static', 'anchor'),
    ('add_rank_relative', 'anchor'),
    *[
        ('add_' + q + '_' + k, 'anchor')
        for q in z.ROUTES
        for k in ('rank', 'rank_near', 'rank_broad', 'support', 'overlay', 'close', 'metric')
    ],
]
assert len(WATCH) == len(set(WATCH)) and set(REF) <= set(WATCH)
assert all({a, h} <= set(WATCH) for a, h in PARTITIONS)


def extend(values, base, keys):
    bank = dict(zip(z.FORECASTS, values.T, strict=True))
    out = {key: base[:, keys.index(key)] for key in BASE}
    for axis in z.ROUTES:
        for label in z.TYPES:
            for mode in ('near', 'broad'):
                x = [bank[f'{axis}_{policy}_{mode}_{label}'] for policy in z.POLICY]
                out[f'{axis}_{label}_{mode}'] = 0.5 * (x[0] + x[1])
            root = f'{axis}_{label}'
            out[root] = out[root + '_near'] - out[root + '_broad']
        for policy in z.POLICY:
            out[axis + '_rank_' + policy] = bank[f'{axis}_{policy}_near_rank'] - bank[f'{axis}_{policy}_broad_rank']
        out[axis + '_overlay'] = 0.5 * (out[axis + '_rank'] + out[axis + '_support'])
        out[axis + '_shuffle'] = np.column_stack([out[axis + '_' + key] for key in z.NULL]).mean(1)
    for key in TERMS + SENS + list(z.NULL):
        out[key] = 0.5 * (out['protein_' + key] + out['drug_' + key])
    np.testing.assert_allclose(out['rank'], 0.5 * (out['rank_static'] + out['rank_relative']), atol=1.0e-12)
    np.testing.assert_allclose(out['rank'], out['rank_near'] - out['rank_broad'], atol=1.0e-12)
    np.testing.assert_allclose(out['shuffle'], np.mean([out[a] for a in z.NULL], axis=0), atol=1.0e-12)
    for key in COMP:
        out[key] = out['anchor'] + 0.25 * out[key[4:]]
    out['unit_rank'] = out['anchor'] + out['rank']
    # Keep the previous seven controls last for the four additive motif assertions.
    issued = {k: out[k] for k in WATCH}
    for name in f.NAMES[-7:]:
        issued[name] = base[:, keys.index(name)]
    return issued


def gather(tag, series, pin, source, report):
    home, tmp = s.paths(tag, series)
    assert b.sha(home / 'issued.json') == pin
    lock = b.get(home / 'issued.json')
    assert lock['cohort'] == tag and not lock['reviewed'] and len(lock['files']) == 96
    assert b.sha(home / 'design.json') == lock['design']
    spec = b.get(home / 'design.json')
    assert spec['code'] == b.sha(Path(z.__file__)) and spec['plan'] == b.sha(Path(z.__file__).with_name('VOTES.md'))
    assert spec['forecasts'] == list(z.FORECASTS) and spec['axes'] == z.a.AXES[tag] and spec['draws'] == z.NULLS
    assert spec['policy'] == 'development' and spec['fit'] == source
    archive = t.ROOT / 'shrinkReadA' / tag
    assert b.sha(archive / 'verified.json') == report
    receipt = b.get(archive / 'verified.json')
    assert (
        receipt['tag'] == tag and receipt['source'] == source and b.sha(archive / 'issuance.json') == receipt['locked']
    )
    origin = b.get(archive / 'issuance.json')
    assert origin['models'] == source and origin['code'] == b.sha(Path(parent.__file__))
    prior, old, keys, _ = parent.gather(
        tag, 'shrinkA', source, *[origin[k] for k in ('source', 'original', 'previous', 'context')]
    )
    assert origin['methods'] == keys and origin['scores'] == {str(sd): b.digest(q[1]) for sd, q in old.items()}
    earlier = s.paths(tag, 'shrinkA')[0]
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
            assert ctrl['training_labels'] == b.get(previous)['spec']['training_labels']
            model = record.with_suffix('.npz')
            assert not data['held_outcomes'] and b.sha(model) == data['model'] and model.stat().st_size == data['size']
            assert data['state'] == {k: b.digest(w) for k, w in b.array(model).items()}
            path = tmp / (stem + '.npz')
            assert b.sha(path) == data['issued']
            values = b.array(path)
            np.testing.assert_array_equal(values['query'], j)
            assert values['score'].shape == (len(j), len(z.FORECASTS)) and b.digest(values['score']) == data['score']
            x[j] = values['score']
            count[j] += 1
            audit.append(
                dict(seed=sd, cell=cell, receiving=len(j), training=len(i), bytes=data['size'], **data['diagnostic'])
            )
        assert np.all(count == 1) and np.isfinite(x).all()
        predictions = extend(x, table, keys)
        assert names is None or names == list(predictions)
        names = list(predictions)
        scores[sd] = fold, np.column_stack(list(predictions.values()))
    return prior, scores, names, audit


FLIPS = [
    'add_increment_projected',
    'add_rank',
    'add_rank_near',
    'add_rank_broad',
    'add_close',
    'add_metric',
    'add_support',
    'add_overlay',
    'add_shuffle',
    'add_rank_static',
    'add_rank_relative',
    *[
        'add_' + axis + '_' + vote
        for axis in z.ROUTES
        for vote in ('rank', 'rank_near', 'rank_broad', 'support', 'overlay', 'close', 'metric')
    ],
]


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
    for mode in ('', 'protein_', 'drug_'):

        def votes(key):
            ix = KEYS.index(mode + key)
            return np.sign(scores[left, ix] - scores[right, ix]).astype('i4') + 1

        indices = label * 27 + votes('rank') * 9 + votes('support') * 3 + ref
        grid = np.bincount(indices, minlength=81).reshape(3, 3, 3, 3)
        np.testing.assert_array_equal(grid.sum((1, 2, 3)), counts)
        joint.append(grid)
    return entries, np.stack(joint)


def overlap(stacked):
    total = np.sum(np.stack(stacked), axis=0)
    assert total.shape == (3, 3, 3, 3, 3)
    out = []
    for w, mode in enumerate(('combined', 'protein_donor', 'drug_donor')):
        for k, scope in enumerate(('neither', 'drug', 'protein')):
            for a, rank in enumerate(('wrong', 'tie', 'correct')):
                for level, graph in enumerate(('wrong', 'tie', 'correct')):
                    counts = total[w, k, a, level]
                    out.append(
                        dict(
                            mode=mode,
                            scope=scope,
                            rank=rank,
                            support=graph,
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
    np.testing.assert_array_equal(np.unpackbits(fit['signs'])[: len(i)], labels)
    (dx, d), (dq, qd), (tx, p), (tq, qp) = z.v.partition(data, i, j)
    d, p, qd, qp = [u.ravel() for u in (d, p, qd, qp)]
    for key, v in [('drugs', dx), ('proteins', tx), ('compound', d), ('receptor', p)]:
        np.testing.assert_array_equal(fit[key], v)
    chem = z.v.similarity(VIEWS, 'chemical', dq, dx)
    bio = z.v.similarity(VIEWS, 'protein', tq, tx)
    restored, state, audit = z.fit(chem, bio, d, p, qd, qp, labels, sd, cell)
    assert card['score'] == b.digest(restored)
    for key, item in state.items():
        np.testing.assert_array_equal(fit[key], item)
    assert set(audit) == set(card['diagnostic'])
    for key, num in audit.items():
        np.testing.assert_allclose(num, card['diagnostic'][key], atol=1.0e-10)
    # Check repeated query inputs have exactly the same broad control inside one rectangle.
    for axis, idx in [('drug', qp), ('protein', qd)]:
        _, rev = np.unique(idx, return_index=True)
        broad = x[j, KEYS.index(axis + '_rank_broad')]
        np.testing.assert_allclose(broad[rev][idx], broad, atol=1.0e-12)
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
    VIEWS, digest = b.views(tag, z.a.DRUG + z.m.VARS + ('linked',))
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
    files = b.evaluate(tag, data, path, 'ordinal_transport', REF, ())
    support, tables = core.pooled(data, WATCH, REF, path)
    means = terms.mean(0)
    with (path / 'summary.tsv').open() as fp:
        for row in csv.DictReader(fp, delimiter='\t'):
            np.testing.assert_allclose([float(row[k]) for k in COLUMNS], means[keys.index(row['method'])], atol=1.0e-10)
    summary = t.ROOT / 'shrinkReadA' / tag / 'summary.tsv'
    assert b.sha(summary) == b.get(summary.with_name('verified.json'))['files']['summary.tsv']
    with summary.open() as fp:
        old = {x['method']: x for x in csv.DictReader(fp, delimiter='\t')}
    for key in BASE:
        np.testing.assert_allclose([float(old[key][k]) for k in COLUMNS], means[keys.index(key)], atol=1.0e-10)
    parent.PARTITIONS = PARTITIONS
    tables['partitions'], tables['stability'] = parent.partition_effects(terms, keys)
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
        draws=z.NULLS,
        panels=len(z.ROUTES),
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


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('tag', choices=list(z.a.AXES))
    ap.add_argument('--series', default='votesA')
    for key in ('pin', 'source', 'report'):
        ap.add_argument('--' + key, required=True)
    ap.add_argument('--output', default='votesReadA')
    opt = ap.parse_args()
    with threadpool_limits(1):
        import test_votes22

        test_votes22.run()
        audit(opt.tag, opt.series, opt.pin, opt.source, opt.report, opt.output)
