"""Locked forecasts and paired readout for the averaging follow-up."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse, csv, os, multiprocessing as mp
import numpy as np
from threadpoolctl import threadpool_limits
import shrink22 as h
import rotate_read22 as parent
from rotate_read22 import b, s, t, f, m, core, COLUMNS

BASE = ['anchor', 'full', 'catalogue', 'sequence', 'catalogue_conditional', 'full_conditional']
EARLIER = ['functional', 'seq_functional', 'physical', 'seq_physical', 'add_functional', 'add_physical']
ALL = [a + '_' + k for a in h.HEADS for k in h.FORMS]
AUX = ['increment_' + k for k in h.FORMS]
EXTRA = [
    'cycle_projected_change',
    'cycle_rotated_change',
    'surface_projected_change',
    'surface_rotated_change',
    'increment_projected_change',
    'increment_rotated_change',
]
FIXED = [a + '_' + k + '_fixed' for a in h.HEADS for k in h.FIXED]
WATCH = (
    BASE
    + EARLIER
    + FIXED
    + ALL
    + AUX
    + EXTRA
    + ['add_' + key for key in ALL + AUX + EXTRA]
    + ['unit_' + key for key in AUX + EXTRA]
)
REF = [
    'anchor',
    'catalogue',
    'catalogue_conditional',
    'functional',
    'seq_functional',
    'cycle_original',
    'cycle_projected',
    'surface_original',
    'surface_projected',
    'additive_projected',
    'add_increment_original',
    'add_increment_projected',
]
GROUPS = ['catalogue_conditional', *ALL, *AUX]


def items(name):
    if name == 'catalogue_conditional':
        return [name + str(j) for j in range(h.r.DRAWS)]
    return [name + '_' + str(j) for j in range(h.r.DRAWS)]


def extend(values, before, keys):
    out = {name: before[:, keys.index(name)] for name in BASE + EARLIER + items('catalogue_conditional')}
    out.update(dict(zip(h.FORECASTS, values.T, strict=True)))
    np.testing.assert_array_equal(out['cycle_original_fixed'], out['catalogue'])
    for arm in h.FORMS:
        for j in range(h.r.DRAWS):
            k = arm + '_' + str(j)
            out['increment_' + k] = out['surface_' + k] - out['additive_' + k]
    for name in ALL + AUX:
        preds = np.column_stack([out[k] for k in items(name)])
        out[name] = preds.mean(1)
    for name in EXTRA:
        key = name[: -len('_change')]
        out[name] = out[key] - out[key.partition('_')[0] + '_original']
    for key in ALL + AUX + EXTRA:
        out['add_' + key] = out['anchor'] + 0.25 * out[key]
    for key in AUX + EXTRA:
        out['unit_' + key] = out['anchor'] + out[key]
    # The additive negative controls must be last for the interaction motif invariance test.
    for key in f.NAMES[-7:]:
        out[key] = before[:, keys.index(key)]
    assert len(set(WATCH)) == len(WATCH) and set(REF) <= set(WATCH) <= set(out)
    return out


def gather(tag, series, pin, source, original, previous, context):
    home, tmp = s.paths(tag, series)
    assert b.sha(home / 'issued.json') == pin
    lock = b.get(home / 'issued.json')
    assert lock['cohort'] == tag and not lock['reviewed'] and len(lock['files']) == 96
    assert b.sha(home / 'design.json') == lock['design']
    spec = b.get(home / 'design.json')
    assert spec['code'] == b.sha(Path(h.__file__)) and spec['plan'] == b.sha(Path(h.__file__).with_name('SHRINK.md'))
    assert spec['forecasts'] == list(h.FORECASTS) and spec['axes'] == h.a.AXES[tag]
    assert spec['policy'] == 'development' and spec['fit'] == source
    prior, old, keys, _, _ = parent.gather(tag, 'rotateA', source, original, previous, context)
    # Restore only the four original single-view controls and their two issued correction references.
    hist, storage = s.paths(tag, 'viewsA')
    assert b.sha(hist / 'issued.json') == original
    cards = b.get(hist / 'issued.json')
    oldroot = s.paths(tag, 'rotateA')[0]
    notices = b.get(oldroot / 'issued.json')
    scores = {}
    names = None
    audit = []
    for sd, (fold, base) in old.items():
        values = np.full((len(fold), len(h.FORECASTS)), np.nan)
        count = np.zeros(len(fold), 'i4')
        extra = np.full((len(fold), 4), np.nan)
        for cell in range(16):
            stem = f'{sd}_{cell:02d}'
            i, j = b.cut(fold, cell)
            note = home / 'fits' / (stem + '.json')
            model = note.with_suffix('.npz')
            file = tmp / (stem + '.npz')
            assert b.sha(note) == lock['files'][stem]
            rec = b.get(note)
            config = rec['spec']
            assert config['sd'] == sd and config['cell'] == cell and config['design'] == lock['design']
            assert config['train'] == b.digest(i) and config['held'] == b.digest(j)
            assert config['prior'] == notices['files'][stem]
            earlier = b.get(oldroot / 'fits' / (stem + '.json'))
            assert config['training_labels'] == earlier['spec']['training_labels']
            assert rec['model'] == b.sha(model) and rec['size'] == model.stat().st_size
            assert not rec['held_outcomes'] and set(rec['coefficients']) == set(h.FORECASTS)
            archive = b.array(model)
            assert rec['state'] == {k: b.digest(arr) for k, arr in archive.items()}
            for label in h.HEADS:
                assert b.digest(archive[label]) == rec['coefficients'][label + '_projected_fixed']
            assert archive['boot_ids'].shape[0] == h.r.DRAWS
            assert rec['diagnostic']['active'] == len(archive['kept'])
            assert rec['issued'] == b.sha(file) and rec['drift'] < 1e-7
            data = b.array(file)
            assert data['score'].shape == (len(j), len(h.FORECASTS)) and rec['score'] == b.digest(data['score'])
            np.testing.assert_array_equal(data['query'], j)
            values[j] = data['score']
            study = hist / 'fits' / (stem + '.json')
            assert b.sha(study) == cards['files'][stem]
            path = storage / (stem + '.npz')
            assert b.sha(path) == b.get(study)['issued']
            control = b.array(path)
            np.testing.assert_array_equal(control['query'], j)
            extra[j] = control['score'][:, [h.m.FORECASTS.index(k) for k in EARLIER[:4]]]
            count[j] += 1
            audit.append(
                dict(
                    seed=sd,
                    cell=cell,
                    receiving=len(j),
                    training=len(i),
                    bytes=rec['size'],
                    drift=rec['drift'],
                    **rec['diagnostic'],
                )
            )
        assert np.all(count == 1) and np.isfinite(values).all()
        assert np.isfinite(extra).all()
        neural = base[:, keys.index('anchor')]
        extra = np.column_stack((extra, neural + 0.25 * extra[:, 0], neural + 0.25 * extra[:, 2]))
        output = extend(values, np.column_stack((base, extra)), keys + EARLIER)
        assert names is None or names == list(output)
        names = list(output)
        scores[sd] = fold, np.column_stack(list(output.values()))
    return prior, scores, names, audit


def role(task):
    sd, cell = task
    z = f.DATA[sd]
    fold, raw = f.SCORES[sd]
    i, j = b.cut(fold, cell)
    b.disjoint(z, i, j)
    a = ROOT / 'fits' / f'{sd}_{cell:02d}.npz'
    weights = b.array(a)
    base = b.array(m.HOME / 'fits' / a.name)
    for key in ('drug', 'protein', 'kept'):
        np.testing.assert_array_equal(weights[key], base[key])
    endpoints = np.unique(z['drug'][i])
    for k, draw in enumerate(weights['boot_ids']):
        rng = np.random.default_rng([h.SEED, sd, cell, k])
        np.testing.assert_array_equal(draw, rng.choice(endpoints, min(len(endpoints), h.a.LANDMARKS), replace=True))
        assert not np.intersect1d(draw, z['drug'][j]).size
    report, summary = m.role(task)
    rows = []
    for key in GROUPS:
        ids = [COLUMNS_ALL.index(k) for k in items(key)]
        mat = raw[np.ix_(j, ids)]
        avg = mat.mean(1)
        np.testing.assert_allclose(avg, raw[j, COLUMNS_ALL.index(key)], atol=1e-12)
        offset = 0.5 if key.startswith(('cycle', 'catalogue', 'increment')) else 0.0
        truth = z['y'][j].astype('d') - offset
        error = float(np.mean((truth[:, None] - mat) ** 2))
        ensemble = float(np.mean((truth - avg) ** 2))
        variance = float(np.mean(mat.var(1)))
        assert abs(error - ensemble - variance) < 1e-10
        rows.append([error, ensemble, variance])
    return report, summary, np.asarray(rows)


def dispersion(stats, terms, keys):
    table = []
    means = terms.mean(0)
    for j, key in enumerate(GROUPS):
        fields = {}
        ids = [keys.index(k) for k in items(key)]
        for k, z in enumerate(COLUMNS):
            values = means[ids, k]
            final = means[keys.index(key), k]
            fields.update(
                {
                    z + '_mean': values.mean(),
                    z + '_min': min(values),
                    z + '_max': max(values),
                    z + '_final': final,
                    z + '_gain': final - values.mean(),
                    z + '_beaten': int(np.sum(values < final)),
                }
            )
        e, fitted, var = stats[:, j, :].mean(0)
        table.append(dict(method=key, individual_error=e, ensemble_error=fitted, variance=var, **fields))
    return table


PARTITIONS = (
    ('catalogue_conditional', 'catalogue'),
    ('cycle_projected', 'cycle_original'),
    ('cycle_rotated', 'cycle_original'),
    ('cycle_original', 'functional'),
    ('cycle_joined', 'cycle_sequence'),
    ('surface_projected', 'surface_original'),
    ('surface_projected', 'additive_projected'),
    ('surface_joined', 'surface_sequence'),
    ('add_increment_original', 'anchor'),
    ('add_increment_projected', 'anchor'),
    ('add_increment_rotated', 'anchor'),
    ('add_cycle_projected', 'anchor'),
    ('add_surface_projected', 'anchor'),
)


def partition_effects(terms, keys):
    # Infer the order of the two omitted axes from cluster membership independently in each allocation.
    def pure(labels, groups):
        return sum(len(np.unique(labels[groups == i])) for i in range(4)) == len(np.unique(labels))

    rows = []
    for offset, sd in enumerate(b.SEEDS):
        bank = f.DATA[sd]
        fold = bank['fold']
        spans = [fold // 4, fold % 4]
        drug = [pure(bank['dc'], a) and pure(bank['drug'], a) for a in spans]
        prot = [pure(bank['tc'], a) and pure(bank['t'], a) for a in spans]
        assert sum(drug) == sum(prot) == 1 and drug != prot
        for axis, which, unit, identity in [
            ('drug', drug.index(True), 'dc', 'drug'),
            ('protein', prot.index(True), 'tc', 't'),
        ]:
            for group in range(4):
                keep = spans[which] == group
                cells = np.unique(fold[keep]).astype('i8')
                assert len(cells) == 4 and int(keep.sum()) == int(np.isin(fold, cells).sum())
                panel = terms[offset * 16 + cells].mean(0)
                metadata = dict(
                    seed=sd,
                    axis=axis,
                    group=group,
                    cells=len(cells),
                    records=int(keep.sum()),
                    groups=len(np.unique(bank[unit][keep])),
                    entities=len(np.unique(bank[identity][keep])),
                )
                for arm, ref in PARTITIONS:
                    delta = panel[keys.index(arm)] - panel[keys.index(ref)]
                    rows.append(dict(method=arm, reference=ref, **metadata, **dict(zip(COLUMNS, delta, strict=True))))
    summary = []
    for axis in ('drug', 'protein'):
        for arm, ref in PARTITIONS:
            part = [q for q in rows if q['method'] == arm and q['reference'] == ref and q['axis'] == axis]
            assert len(part) == 24
            for pos, label in enumerate(COLUMNS):
                delta = np.array([u[label] for u in part])
                expected = (terms[:, keys.index(arm), pos] - terms[:, keys.index(ref), pos]).mean()
                assert abs(delta.mean() - expected) < 1e-12
                summary.append(
                    dict(
                        method=arm,
                        reference=ref,
                        axis=axis,
                        metric=label,
                        groups=len(part),
                        positive=int((delta > 0).sum()),
                        mean=delta.mean(),
                        low=delta.min(),
                        median=np.median(delta),
                        high=delta.max(),
                        without_best=(delta.sum() - delta.max()) / (len(part) - 1),
                    )
                )
    return rows, summary


def audit(tag, series, pin, source, original, previous, context, target):
    global ROOT, COLUMNS_ALL
    assert __debug__ and series.isalnum() and target.isalnum() and 'F5_REVIEW' not in os.environ
    ROOT = s.paths(tag, series)[0]
    prior, f.SCORES, keys, details = gather(tag, series, pin, source, original, previous, context)
    COLUMNS_ALL = keys
    path = t.ROOT / target / tag
    path.mkdir(parents=True, exist_ok=True)
    note = dict(
        tag=tag,
        series=series,
        code=b.sha(Path(__file__)),
        models=pin,
        source=source,
        original=original,
        previous=previous,
        context=context,
        methods=keys,
        scores={str(sd): b.digest(x[1]) for sd, x in f.SCORES.items()},
    )
    lock = path / 'issuance.json'
    if not lock.exists():
        b.write(lock, note)
    assert b.get(lock) == note
    b.log('Issued', tag, b.sha(lock))
    m.PROTEIN, digest = b.views(tag, h.m.VARS + ('linked',))
    assert digest == h.a.AXES[tag]
    f.DATA = {sd: b.pack(tag, sd) for sd in b.SEEDS}
    with ProcessPoolExecutor(max_workers=min(20, b.THREADS), mp_context=mp.get_context('fork')) as pool:
        replies = list(pool.map(role, [(sd, j) for sd in b.SEEDS for j in range(16)]))
    vals = []
    results = {}
    spread = []
    for (_, _, records), score, detail in replies:
        vals.append(score)
        spread.append(detail)
        for name, v in records.items():
            results.setdefault(name, []).append(v)
    assert len(results) == prior['summary']['distinct_cycles']
    assert sum(map(len, results.values())) == prior['summary']['complete_cycles']
    terms = np.stack(vals)
    assert terms.shape == (96, len(keys), 6) and np.isfinite(terms).all()
    assert set(REF) <= set(WATCH) <= set(keys)
    data = {sd: (f.DATA[sd], {k: f.SCORES[sd][1][:, keys.index(k)] for k in WATCH}) for sd in b.SEEDS}
    files = b.evaluate(tag, data, path, 'matched_projection', REF, ())
    report, tables = core.pooled(data, WATCH, REF, path)
    means = terms.mean(0)
    with (path / 'summary.tsv').open() as fp:
        for row in csv.DictReader(fp, delimiter='\t'):
            np.testing.assert_allclose([float(row[k]) for k in COLUMNS], means[keys.index(row['method'])], atol=1e-10)
    ref = t.ROOT / 'rotateReadA' / tag
    summary = ref / 'summary.tsv'
    assert b.sha(summary) == b.get(ref / 'verified.json')['files']['summary.tsv']
    with summary.open() as fp:
        old = {x['method']: x for x in csv.DictReader(fp, delimiter='\t')}
    for key in BASE:
        np.testing.assert_allclose([float(old[key][k]) for k in COLUMNS], means[keys.index(key)], atol=1e-10)
    previous_summary = t.ROOT / 'viewsReadA' / tag / 'summary.tsv'
    assert b.sha(previous_summary) == b.get(previous_summary.with_name('verified.json'))['files']['summary.tsv']
    with previous_summary.open() as fp:
        controls = {x['method']: x for x in csv.DictReader(fp, delimiter='\t')}
    for key in EARLIER:
        np.testing.assert_allclose([float(controls[key][k]) for k in COLUMNS], means[keys.index(key)], atol=1e-10)
    tables['partitions'], tables['stability'] = partition_effects(terms, keys)
    m.WATCH = WATCH
    tables.update(
        alternatives=[dict(method=k, **dict(zip(COLUMNS, v, strict=True))) for k, v in zip(keys, means, strict=True)],
        eligibility=details,
        dispersion=dispersion(np.asarray(spread), terms, keys),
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
        draws=h.r.DRAWS,
        models=len(h.FORECASTS) * 96,
        cycles=len(results),
        pooled_support=report,
        match=b.sha(summary),
        weights_bytes=sum(row['bytes'] for row in details),
    )
    receipt = path / 'verified.json'
    b.write(receipt, proof)
    b.log('Closed', tag, b.sha(receipt))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('tag', choices=list(h.a.AXES))
    ap.add_argument('--series', default='shrinkA')
    for key in ('pin', 'source', 'original', 'previous', 'context'):
        ap.add_argument('--' + key, required=True)
    ap.add_argument('--output', default='shrinkReadA')
    opt = ap.parse_args()
    with threadpool_limits(1):
        import test_shrink22

        test_shrink22.run()
        audit(opt.tag, opt.series, opt.pin, opt.source, opt.original, opt.previous, opt.context, opt.output)
