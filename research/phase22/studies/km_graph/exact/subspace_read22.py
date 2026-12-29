"""Technical verification and development readout of the exact interaction contrasts."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse, os, multiprocessing as mp, csv
import numpy as np
from threadpoolctl import threadpool_limits
import subspace22 as s
import repeat_read22 as rr
import bridge_review22 as core
import coldmetric

b, t, f = s.b, s.t, rr.f
REF = ('anchor', 'main', 'reassigned', 'maximum', 'vertex', 'extended', 'historical_exact')
COMB = ('main', 'extended', 'square', 'annotation', 'reassigned', 'maximum', 'vertex', 'specific')
NOTES = (
    'anchor',
    'main',
    'historical_exact',
    'balanced',
    'static',
    'reassigned',
    'crossed',
    'maximum',
    'vertex',
    'global',
    'extended',
    'specific',
    'local',
    'square',
    'language',
    'annotation',
    'loose',
    'tight',
    'add_main_0.25',
    'add_extended_0.25',
    'add_specific_0.25',
)
COLUMNS = ('auroc', 'ap', 'within_drug', 'pairs_drug', 'within_protein', 'pairs_protein')


def blend(raw, base):
    out = dict(zip(s.METHODS, raw.T, strict=True))
    out['specific'] = out['main'] - out['vertex']
    out['symmetric'] = out['main'] - 0.5 * (out['crossed'] + out['reassigned'])
    ref = base[:, f.NAMES.index('anchor')]
    for key in COMB:
        for power in (0.25, 1.0):
            out[f'add_{key}_{power:g}'] = ref + power * out[key]
    # Preserve the seven final history terms for the formal additive null checks.
    assert set(out) & set(f.NAMES) == {'global'}
    return out


def load(tag, fit, series, pin):
    src, tmp = s.paths(tag, series)
    assert b.sha(src / 'issued.json') == fit
    rec = b.get(src / 'issued.json')
    assert rec['cohort'] == tag and not rec['reviewed'] and len(rec['files']) == 96
    assert rec['design'] == b.sha(src / 'design.json')
    plan = b.get(src / 'design.json')
    assert plan['restriction'] == 'development' and plan['axes'] == s.a.AXES[tag]
    assert plan['code'] == b.sha(Path(s.__file__)) and plan['plan'] == b.sha(Path(s.__file__).with_name('SUBSPACE.md'))
    assert plan['cohort'] == tag and plan['arms'] == list(s.METHODS)
    rep = t.ROOT / s.r.DESIGN / tag
    assert b.sha(rep / 'issued.json') == plan['source']
    ctrl = b.get(rep / 'issued.json')
    assert b.sha(rep / 'design.json') == ctrl['design'] and not ctrl['reviewed']
    step = b.get(rep / 'design.json')
    prior, _, panels = f.load(tag, pin, step['prior'])
    scopes = []
    scores = {}
    labels = None
    for sd, (fold, base) in panels.items():
        values = np.full((len(fold), len(s.METHODS)), np.nan)
        cover = np.zeros(len(fold), 'i4')
        for cell in range(16):
            stem = f'{sd}_{cell:02d}'
            i, j = b.cut(fold, cell)
            meta = src / 'fits' / (stem + '.json')
            signature = src / 'fits' / (stem + '.npz')
            spot = tmp / (stem + '.npz')
            assert b.sha(meta) == rec['files'][stem]
            event = b.get(meta)
            identity = event['spec']
            assert (
                identity['seed'] == sd
                and identity['cell'] == cell
                and identity['training'] == b.digest(i)
                and identity['held'] == b.digest(j)
            )
            assert event['applied'] == len(j) and event['rows'] == len(i) and not event['application_labels']
            assert identity['design'] == rec['design'] and identity['control'] == ctrl['files'][stem]
            assert event['scratch'] == b.sha(spot) and event['model'] == b.sha(signature)
            assert event['size'] == signature.stat().st_size
            state = b.array(signature)
            assert {name: b.digest(v) for name, v in state.items()} == event['state']
            assert np.array_equal(state['train'], i)
            active = state['rows']
            more = state['extension']
            assert set(active) <= set(more)
            worst = 0.0
            for k in ('d', 'receptor'):
                for name in s.ALL:
                    step_rows = more if name == 'extended' else active
                    coeff = state['w_' + name]
                    assert np.isfinite(coeff).all()
                    worst = max(worst, float(np.max(np.abs(np.bincount(state[k][step_rows], weights=coeff)))))
            assert worst < 1.0e-7
            raw = b.array(spot)
            assert b.digest(raw['score']) == event['digest'] and np.array_equal(raw['query'], j)
            values[j] = raw['score']
            cover[j] += 1
            scope = dict(seed=sd, cell=cell, reference=len(i), receiving=len(j), bytes=event['size'], imbalance=worst)
            for section in ('mobile', 'extended'):
                for name, x in event['details'][section].items():
                    scope[section + '_' + name] = x
            assert scope['mobile_kept'] == len(active) and scope['extended_kept'] == len(more)
            scopes.append(scope)
        assert np.all(cover == 1) and np.isfinite(values).all()
        np.testing.assert_allclose(values[:, s.METHODS.index('vertex')], values[:, len(s.ALL) :].mean(1), atol=1.0e-8)
        out = blend(values, base)
        keys = [*out, *['graph_global' if k == 'global' else k for k in f.NAMES]]
        assert len(set(keys)) == len(keys)
        assert labels is None or keys == labels
        labels = keys
        scores[sd] = fold, np.column_stack([*out.values(), base])
    return labels, prior, scores, scopes, plan


def records(key):
    sd, cell = key
    z = f.DATA[sd]
    fold, values = f.SCORES[sd]
    assert np.array_equal(fold, z['fold'])
    i, j = b.cut(fold, cell)
    b.disjoint(z, i, j)
    stem = f'{sd}_{cell:02d}'
    note = b.get(HOME / 'fits' / (stem + '.json'))
    # Match the int32 training representation in subspace22.worker.
    original = z['y'][i]
    encoded = original.astype('i4')
    np.testing.assert_array_equal(encoded, original)
    assert b.digest(encoded) == note['spec']['outcomes']
    model = b.array(HOME / 'fits' / (stem + '.npz'))
    for key, field, anchor in [('drug', 'd', 'drug'), ('t', 'receptor', 'protein')]:
        assert np.array_equal(z[key][i], model[field])
        assert set(model[anchor]) <= set(z[key][i])
        assert not np.intersect1d(model[anchor], z[key][j]).size
    metrics = coldmetric.stats(z['y'][j], values[j], z['drug'][j], z['t'][j])
    return f.worker((sd, cell)), metrics


def aggregate(out, keys, z, names):
    v = np.stack([np.mean(out[k], axis=0) for k in keys])
    cut = np.array([len(k) == 4 for k in keys])
    rows = []
    for scope, kind in [('four', cut), ('all', np.ones(len(keys), bool))]:
        ids = [k for k, flag in zip(keys, kind, strict=True) if flag]
        vals = v[kind]
        wins = (vals > 1.0e-10).astype('d') + 0.5 * (abs(vals) <= 1.0e-10)
        assert np.all(wins[:, names.index('historical_landmark')] == 0.5)
        for weight, w, n, lo, med, high in rr.allocations(ids, z):
            margin, concord = w @ vals, w @ wins
            controls = [names.index(k) for k in s.DRAWS]
            for method in NOTES:
                k = names.index(method)
                base = names.index('anchor')
                rows.append(
                    dict(
                        size=scope,
                        weight=weight,
                        method=method,
                        cycles=len(ids),
                        units=n,
                        subset_min=lo,
                        subset_median=med,
                        subset_max=high,
                        margin=margin[k],
                        concordance=concord[k],
                        anchor_diff=concord[k] - concord[base],
                        minimum=min(concord[controls]),
                        median=np.median(concord[controls]),
                        maximum=max(concord[controls]),
                        ge_observed=int(np.sum(concord[controls] >= concord[k] - 1.0e-10)),
                    )
                )
    return rows


def run(tag, series, fit, pin, target):
    global HOME
    assert __debug__ and 'F5_REVIEW' not in os.environ and series.isalnum() and target.isalnum()
    names, prior, f.SCORES, scopes, plan = load(tag, fit, series, pin)
    HOME = s.paths(tag, series)[0]
    out = t.ROOT / target / tag
    out.mkdir(parents=True, exist_ok=True)
    record = dict(
        tag=tag,
        models=fit,
        series=series,
        context=pin,
        prior=plan['source'],
        code=b.sha(Path(__file__)),
        names=names,
        weights=sum(q['bytes'] for q in scopes),
        scores={str(i): b.digest(v[1]) for i, v in f.SCORES.items()},
    )
    doc = out / 'issuance.json'
    if not doc.exists():
        b.write(doc, record)
    assert b.get(doc) == record
    b.log('Issued', tag, b.sha(doc))
    f.DATA = {sd: b.pack(tag, sd) for sd in b.SEEDS}
    with ProcessPoolExecutor(max_workers=min(20, b.THREADS), mp_context=mp.get_context('fork')) as pool:
        completed = list(pool.map(records, [(sd, j) for sd in b.SEEDS for j in range(16)]))
    values = []
    interactions = {}
    for (_, _, pieces), metrics in completed:
        values.append(metrics)
        for k, arr in pieces.items():
            interactions.setdefault(k, []).append(arr)
    assert len(interactions) == prior['summary']['distinct_cycles']
    assert sum(map(len, interactions.values())) == prior['summary']['complete_cycles']
    assessed = np.stack(values)
    assert np.isfinite(assessed).all() and assessed.shape == (96, len(names), 6)
    means = assessed.mean(0)
    kept = [key for key in names if key not in s.DRAWS and (key in NOTES or key in s.ALL or key.startswith('add_'))]
    assert set(REF) <= set(kept)
    data = {sd: (f.DATA[sd], {key: f.SCORES[sd][1][:, names.index(key)] for key in kept}) for sd in b.SEEDS}
    # The complete forecast set lives in regenerable scratch and has already been signed.
    files = b.evaluate(tag, data, out, 'exact_contrasts', list(REF), ())
    cover, tables = core.pooled(data, kept, list(REF), out)
    with (out / 'summary.tsv').open() as fp:
        report = list(csv.DictReader(fp, delimiter='\t'))
    assert len(report) == len(kept)
    for row in report:
        np.testing.assert_allclose(
            [float(row[key]) for key in COLUMNS], means[names.index(row['method'])], atol=1.0e-10
        )
    assert abs(means[names.index('anchor'), 0] - {'bindingdb': 0.712380, 'biosnap': 0.846976}[tag]) < 1.0e-6
    tables.update(
        geometry=scopes,
        placement=aggregate(interactions, sorted(interactions), f.DATA[b.SEEDS[0]], names),
        manifest_scores=[
            dict(method=method, **dict(zip(COLUMNS, v, strict=True))) for method, v in zip(names, means, strict=True)
        ],
    )
    for key, table in tables.items():
        path = out / (key + '.tsv')
        b.table(path, table)
        files[path.name] = b.sha(path)
    card = dict(
        policy='development',
        tag=tag,
        locked=b.sha(doc),
        files=files,
        source=fit,
        cells=96,
        weights_bytes=record['weights'],
        pooled_support=cover,
        cycles=len(interactions),
        names=len(names),
    )
    report = out / 'verified.json'
    b.write(report, card)
    b.log('Closed', tag, b.sha(report))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('tag', choices=list(s.a.AXES))
    p.add_argument('--series', default=s.SERIES)
    p.add_argument('--fit', required=True)
    p.add_argument('--context', required=True)
    p.add_argument('--output', default='exactReadA')
    args = p.parse_args()
    with threadpool_limits(1):
        run(args.tag, args.series, args.fit, args.context, args.output)
