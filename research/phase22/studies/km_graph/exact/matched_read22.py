"""Read exact interaction assignments against repeated matched receptor remappings."""

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse, os, multiprocessing as mp, csv
import numpy as np
from threadpoolctl import threadpool_limits
import matched_views22 as m
import subspace_read22 as earlier
import bridge_review22 as core
import coldmetric

b, s, t, rr, f = m.b, m.s, m.t, earlier.rr, earlier.f
COLUMNS = earlier.COLUMNS
REF = [
    'anchor',
    'full',
    'catalogue',
    'sequence',
    'control',
    'placebo',
    'full_strict',
    'full_binned',
    'catalogue_strict',
    'catalogue_binned',
]
WATCH = tuple(
    ['anchor', *m.BLOCKS]
    + [q + '_' + h for h in m.KINDS for q in m.FAMILIES]
    + [
        'add_full_strict',
        'add_full_binned',
        'add_catalogue_strict',
        'add_catalogue_binned',
        'add_catalogue',
        'add_full',
        'add_functional',
        'add_physical',
        'add_sequence',
        'add_control',
        'add_regional',
        'add_catalogue_minus_sequence',
    ]
)
ARMS = (
    'full',
    'catalogue',
    'sequence',
    'functional',
    'physical',
    'regional',
    'cavity',
    'control',
    'seq_physical',
    'seq_functional',
    'seq_regional',
    'augmented',
)


def calibrated(values, anchor):
    out = dict(zip(m.FORECASTS, values.T, strict=True))
    for kind in m.KINDS:
        for name in m.FAMILIES:
            avg = np.column_stack([out[f'{name}_{kind}{i}'] for i in range(m.NC)]).mean(1)
            key = name + '_' + kind
            out[key] = avg
            delta = out[name] - avg
            out['delta_' + key] = delta
            out['add_' + key] = anchor + 0.25 * delta
            out['boost_' + key] = anchor + delta
    for name in ARMS:
        out['add_' + name] = anchor + 0.25 * out[name]
    out['add_catalogue_minus_sequence'] = anchor + 0.25 * (out['catalogue'] - out['sequence'])
    out['add_functional_minus_sequence'] = anchor + 0.25 * (out['seq_functional'] - out['sequence'])
    out['add_physical_minus_sequence'] = anchor + 0.25 * (out['seq_physical'] - out['sequence'])
    out['add_cavity_control'] = anchor + 0.25 * (out['full'] - out['control'])
    return out


def gather(tag, series, pin, original, check):
    home, storage = s.paths(tag, series)
    stamp = home / 'issued.json'
    assert b.sha(stamp) == pin
    rec = b.get(stamp)
    assert not rec['reviewed'] and rec['cohort'] == tag and len(rec['files']) == 96
    plan = home / 'design.json'
    assert b.sha(plan) == rec['design']
    cfg = b.get(plan)
    assert cfg['tag'] == tag and cfg['code'] == b.sha(Path(m.__file__))
    assert cfg['plan'] == b.sha(Path(m.__file__).with_name('MATCHED_VIEWS.md'))
    assert cfg['axes'] == m.a.AXES[tag] and cfg['forecasts'] == list(m.FORECASTS)
    assert cfg['fit'] == original
    legacy, prev, models, _, _ = earlier.load(tag, original, 'exactB', check)
    bank = s.paths(tag, 'exactB')[0]
    prior = b.get(bank / 'issued.json')
    positions = [legacy.index(k) for k in ('main', 'annotation')]
    endings = [legacy.index(k) for k in f.NAMES[-7:]]
    table = []
    audit = []
    scores = {}
    names = None
    for sd, (fold, raw) in models.items():
        output = np.full((len(fold), len(m.FORECASTS)), np.nan)
        count = np.zeros(len(fold), 'i4')
        for cell in range(16):
            stem = f'{sd}_{cell:02d}'
            i, j = b.cut(fold, cell)
            file = home / 'fits' / (stem + '.json')
            model = home / 'fits' / (stem + '.npz')
            issued = storage / (stem + '.npz')
            assert b.sha(file) == rec['files'][stem]
            card = b.get(file)
            here = card['spec']
            assert not card['held_outcomes'] and here['sd'] == sd and here['cell'] == cell
            assert here['train'] == b.digest(i) and here['held'] == b.digest(j)
            assert here['design'] == rec['design'] and here['prior'] == prior['files'][stem]
            assert card['model'] == b.sha(model) and card['issued'] == b.sha(issued)
            assert card['bytes'] == model.stat().st_size
            arrays = b.array(model)
            assert {k: b.digest(x) for k, x in arrays.items()} == card['state']
            assert set(card['coefficients']) == set(m.FORECASTS)
            for name in m.STORE:
                assert b.digest(arrays['coef_' + name]) == card['coefficients'][name]
            data = b.array(issued)
            assert np.array_equal(data['query'], j)
            assert card['score'] == b.digest(data['score'])
            output[j] = data['score']
            count[j] += 1
            assert card['drift'] < 1.0e-6
            cov = card['coverage']
            assert len(arrays['kept']) == cov['mobile'] and cov['rows'] == len(i)
            assert len(card['shifts']) == 2 * m.NC
            for v in card['shifts']:
                assert v['kind'] in m.KINDS and v['all_rows'] == len(i)
                assert v['mobile_rows'] == cov['mobile'] and v['mobile_changed'] <= v['mobile_moved']
                if v['kind'] == 'strict':
                    assert v['exposure_shift'] == 0
                table.append(dict(seed=sd, cell=cell, **v))
            audit.append(dict(seed=sd, cell=cell, bytes=card['bytes'], receiving=len(j), drift=card['drift'], **cov))
        assert np.all(count == 1) and np.isfinite(output).all()
        np.testing.assert_array_equal(output[:, :2], raw[:, positions])
        reference = raw[:, legacy.index('anchor')]
        new = calibrated(output, reference)
        keys = ['anchor', *new, *f.NAMES[-7:]]
        assert len(keys) == len(set(keys)) and (names is None or keys == names)
        names = keys
        scores[sd] = fold, np.column_stack([reference, *new.values(), raw[:, endings]])
    return home, prev, scores, names, table, audit


def role(task):
    sd, cell = task
    z = f.DATA[sd]
    fold, full = f.SCORES[sd]
    assert np.array_equal(fold, z['fold'])
    i, j = b.cut(fold, cell)
    b.disjoint(z, i, j)
    stem = f'{sd}_{cell:02d}'
    label = z['y'][i].astype('i4')
    np.testing.assert_array_equal(z['y'][i], label)
    note = b.get(HOME / 'fits' / (stem + '.json'))
    assert note['spec']['training_labels'] == b.digest(label)
    model = b.array(HOME / 'fits' / (stem + '.npz'))
    for key, base in [('t', 'protein'), ('drug', 'drug')]:
        assert set(model[base]) <= set(z[key][i]) and not np.intersect1d(model[base], z[key][j]).size
    (d, di), (qd, qi), (t, ti), (qt, qp) = m.v.partition(z, i, j)
    ti = ti.ravel()
    count = np.bincount(ti)
    pos = np.bincount(ti, weights=label).astype('i8')
    rng = np.random.default_rng(sd * 713 + cell * 2141)
    da = rng.choice(d, min(len(d), m.a.LANDMARKS), replace=False)
    np.testing.assert_array_equal(da, model['drug'])
    features, _, ta = m.a.axis_features(PROTEIN, m.VARS, t, qt, rng)
    np.testing.assert_array_equal(ta, model['protein'])
    active, _ = m.c.possible(di.ravel(), ti, label)
    np.testing.assert_array_equal(model['kept'], np.flatnonzero(active))
    available = (
        np.linalg.norm(features.reshape(len(features), len(m.VARS), -1)[:, len(m.SEQ) : len(m.FULL)], axis=2) > 1.0e-12
    )
    mapped = PROTEIN['linked'][t].astype(bool)
    shifts = []
    for kind in m.KINDS:
        orders = m.maps(count, pos, available, mapped, kind, (sd, cell))
        np.testing.assert_array_equal(model['orders_' + kind], orders)
        for draw, order in enumerate(orders):
            shifts.append(m.assess(features, ti, active, order, count, mapped, kind, draw))
    assert shifts == note['shifts']
    stats = coldmetric.stats(z['y'][j], full[j], z['drug'][j], z['t'][j])
    return f.worker(task), stats


def compare_cycles(pools, z, keys):
    motifs = sorted(pools)
    vals = np.stack([np.mean(pools[k], 0) for k in motifs])
    choices = np.array([len(k) == 4 for k in motifs])
    rows = []
    for scope, pick in [('four', choices), ('all', np.ones(len(choices), bool))]:
        ids = [k for k, on in zip(motifs, pick, strict=True) if on]
        x = vals[pick]
        wins = (x > 1.0e-10).astype('d') + 0.5 * (abs(x) <= 1.0e-10)
        for kind, w, n, lo, mid, hi in rr.allocations(ids, z):
            if kind not in ('unweighted', 'edge', 'pack_cluster', 'drop_tc_edge'):
                continue
            score = w @ x
            ratio = w @ wins
            for name in WATCH:
                idx = keys.index(name)
                rows.append(
                    dict(
                        scope=scope,
                        weight=kind,
                        method=name,
                        motifs=len(ids),
                        units=n,
                        median_pack=mid,
                        margin=score[idx],
                        concordance=ratio[idx],
                        anchor_diff=ratio[idx] - ratio[keys.index('anchor')],
                    )
                )
    return rows


def sum_shifts(shifts):
    fields = [k for k in shifts[0] if k not in ('seed', 'cell', 'kind', 'draw')]
    for kind in m.KINDS:
        for draw in range(m.NC):
            block = [v for v in shifts if v['kind'] == kind and v['draw'] == draw]
            assert len(block) == 96
            yield dict(kind=kind, draw=draw, roles=len(block), **{k: sum(x[k] for x in block) for k in fields})


def audit(tag, series, fit, ancestor, check, target):
    global HOME, PROTEIN
    assert __debug__ and series.isalnum() and target.isalnum() and 'F5_REVIEW' not in os.environ
    HOME, prior, f.SCORES, keys, shifts, details = gather(tag, series, fit, ancestor, check)
    path = t.ROOT / target / tag
    path.mkdir(parents=True, exist_ok=True)
    card = dict(
        tag=tag,
        series=series,
        code=b.sha(Path(__file__)),
        models=fit,
        source=ancestor,
        context=check,
        methods=keys,
        scores={str(sd): b.digest(x[1]) for sd, x in f.SCORES.items()},
    )
    lock = path / 'issuance.json'
    if not lock.exists():
        b.write(lock, card)
    assert b.get(lock) == card
    b.log('Issued', tag, b.sha(lock))
    PROTEIN, digest = b.views(tag, m.VARS + ('linked',))
    assert digest == m.a.AXES[tag]
    f.DATA = {sd: b.pack(tag, sd) for sd in b.SEEDS}
    with ProcessPoolExecutor(max_workers=min(20, b.THREADS), mp_context=mp.get_context('fork')) as pool:
        replies = list(pool.map(role, [(sd, j) for sd in b.SEEDS for j in range(16)]))
    vals = []
    results = {}
    for (_, _, records), score in replies:
        vals.append(score)
        for name, v in records.items():
            results.setdefault(name, []).append(v)
    assert len(results) == prior['summary']['distinct_cycles']
    assert sum(map(len, results.values())) == prior['summary']['complete_cycles']
    terms = np.stack(vals)
    assert terms.shape == (96, len(keys), 6) and np.isfinite(terms).all()
    keep = [k for k in keys if k in WATCH or k.startswith('add_') or k.startswith('delta_') or k.startswith('boost_')]
    assert len(set(keep)) == len(keep) and set(REF) <= set(keep)
    data = {sd: (f.DATA[sd], {k: f.SCORES[sd][1][:, keys.index(k)] for k in keep}) for sd in b.SEEDS}
    files = b.evaluate(tag, data, path, 'exact_views', REF, ())
    report, tables = core.pooled(data, keep, REF, path)
    means = terms.mean(0)
    assert abs(means[keys.index('anchor'), 0] - {'bindingdb': 0.712380, 'biosnap': 0.846976}[tag]) < 1.0e-6
    with (path / 'summary.tsv').open() as fp:
        for row in csv.DictReader(fp, delimiter='\t'):
            np.testing.assert_allclose([float(row[k]) for k in COLUMNS], means[keys.index(row['method'])], atol=1.0e-10)
    # Match the previous formation, resolving full and catalogue at the same level of precision.
    anchor_home = t.ROOT / 'exactReadC' / tag
    summary = anchor_home / 'summary.tsv'
    assert b.sha(summary) == b.get(anchor_home / 'verified.json')['files']['summary.tsv']
    with summary.open() as fp:
        old = {x['method']: x for x in csv.DictReader(fp, delimiter='\t')}
    for key, ref in [('full', 'main'), ('catalogue', 'annotation'), ('anchor', 'anchor')]:
        np.testing.assert_allclose([float(old[ref][k]) for k in COLUMNS], means[keys.index(key)], atol=1.0e-10)
    tables.update(
        alternatives=[dict(method=k, **dict(zip(COLUMNS, v, strict=True))) for k, v in zip(keys, means, strict=True)],
        eligibility=details,
        turnover=list(sum_shifts(shifts)),
        placement=compare_cycles(results, f.DATA[b.SEEDS[0]], keys),
    )
    for key, rows in tables.items():
        dest = path / (key + '.tsv')
        b.table(dest, rows)
        files[dest.name] = b.sha(dest)
    note = dict(
        tag=tag,
        policy='development',
        cells=96,
        locked=b.sha(lock),
        source=fit,
        files=files,
        methods=len(keys),
        maps=m.NC,
        assignments=len(shifts),
        cycles=len(results),
        weights_bytes=sum(v['bytes'] for v in details),
        pooled_support=report,
        match=b.sha(summary),
    )
    receipt = path / 'verified.json'
    b.write(receipt, note)
    b.log('Closed', tag, b.sha(receipt))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('tag', choices=list(m.a.AXES))
    ap.add_argument('--series', default=m.ROOT)
    ap.add_argument('--source', required=True)
    ap.add_argument('--prior', required=True)
    ap.add_argument('--context', required=True)
    ap.add_argument('--output', default='viewsReadA')
    opt = ap.parse_args()
    with threadpool_limits(1):
        audit(opt.tag, opt.series, opt.source, opt.prior, opt.context, opt.output)
