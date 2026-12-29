"""Read the locked synthetic controls, historical assignments and matched genuine displacements."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse, os, multiprocessing as mp, csv
import numpy as np
from threadpoolctl import threadpool_limits
import rotation22 as r
import matched_read22 as m

b, s, t, f = m.b, m.s, m.t, m.f
from matched_read22 import core, COLUMNS

BASE = ['anchor', 'full', 'catalogue', 'sequence', 'full_strict', 'catalogue_strict', 'full_binned', 'catalogue_binned']
DOSES = [a + '_' + k for a in r.m.FAMILIES for k in r.KINDS]
WATCH = BASE + [a + '_' + k + '_eight' for a in r.m.FAMILIES for k in r.m.KINDS] + DOSES + ['add_' + k for k in DOSES]
REF = [
    'anchor',
    'full',
    'catalogue',
    'sequence',
    'full_strict_eight',
    'catalogue_strict_eight',
    'full_binned_eight',
    'catalogue_binned_eight',
    'full_exposure',
    'catalogue_exposure',
]


def extend(values, old, keys):
    out = {key: old[:, keys.index(key)] for key in BASE}
    out.update(dict(zip(r.FORECASTS, values.T, strict=True)))
    for a in r.m.FAMILIES:
        for k in r.m.KINDS:
            block = np.column_stack([old[:, keys.index(a + '_' + k + str(i))] for i in range(r.DRAWS)])
            out[a + '_' + k + '_eight'] = block.mean(1)
        for k in r.KINDS:
            name = a + '_' + k
            out[name] = np.column_stack([out[name + str(j)] for j in range(r.DRAWS)]).mean(1)
            out['add_' + name] = out['anchor'] + 0.25 * (out[a] - out[name])
            out['contrast_' + name] = out[a] - out[name]
    for key in f.NAMES[-7:]:
        out[key] = old[:, keys.index(key)]
    return out


def gather(tag, series, pin, source, original, check):
    home, tmp = s.paths(tag, series)
    stamp = home / 'issued.json'
    assert b.sha(stamp) == pin
    rec = b.get(stamp)
    assert not rec['reviewed'] and rec['cohort'] == tag and len(rec['files']) == 96
    plan = home / 'design.json'
    assert b.sha(plan) == rec['design']
    cfg = b.get(plan)
    assert cfg['tag'] == tag and cfg['code'] == b.sha(Path(r.__file__)) and cfg['maps'] == r.DRAWS
    assert cfg['plan'] == b.sha(Path(r.__file__).with_name('ROTATE.md'))
    assert cfg['axes'] == r.a.AXES[tag] and cfg['forecasts'] == list(r.FORECASTS) and cfg['fit'] == source
    m.HOME, prior, old, keys, _, _ = m.gather(tag, 'viewsA', source, original, check)
    previous = b.get(m.HOME / 'issued.json')
    scores = {}
    names = None
    table = []
    audit = []
    for sd, (fold, base) in old.items():
        values = np.full((len(fold), len(r.FORECASTS)), np.nan)
        cover = np.zeros(len(fold), 'i4')
        for cell in range(16):
            stem = f'{sd}_{cell:02d}'
            i, j = b.cut(fold, cell)
            file = home / 'fits' / (stem + '.json')
            issued = tmp / (stem + '.npz')
            assert b.sha(file) == rec['files'][stem]
            report = b.get(file)
            spec = report['spec']
            assert spec['sd'] == sd and spec['cell'] == cell and spec['train'] == b.digest(i)
            assert spec['held'] == b.digest(j) and spec['design'] == rec['design']
            assert spec['prior'] == previous['files'][stem]
            prev = b.get(m.HOME / 'fits' / (stem + '.json'))
            assert spec['training_labels'] == prev['spec']['training_labels']
            assert not report['held_outcomes'] and set(report['coefficients']) == set(r.FORECASTS)
            assert report['issued'] == b.sha(issued) and report['drift'] < 1e-7
            payload = b.array(issued)
            assert payload['score'].shape == (len(j), len(r.FORECASTS))
            np.testing.assert_array_equal(payload['query'], j)
            assert report['score'] == b.digest(payload['score'])
            values[j] = payload['score']
            cover[j] += 1
            controls = report['shifts']
            assert len(controls) == len(r.KINDS) * r.DRAWS
            assert {(z['kind'], z['draw']) for z in controls} == {(q, n) for q in r.KINDS for n in range(r.DRAWS)}
            for row in controls:
                assert row['mobile'] == prev['coverage']['mobile']
                assert row['cov'] < 2e-8 and row['mean'] < 2e-8 and row['changed_high'] <= row['high']
                if row['kind'] != 'free':
                    assert row['trend'] < 2e-6
                if row['kind'] == 'conditional':
                    assert row['cross'] < 2e-8
                if row['kind'].endswith('size') and row['matched']:
                    assert abs(row['change'] - row['target']) < 1e-7
                table.append(dict(seed=sd, cell=cell, **row))
            audit.append(
                dict(
                    seed=sd,
                    cell=cell,
                    receiving=len(j),
                    training=len(i),
                    drift=report['drift'],
                    mobile=prev['coverage']['mobile'],
                    digest=b.sha(file),
                )
            )
        assert np.all(cover == 1) and np.isfinite(values).all()
        np.testing.assert_array_equal(values[:, :2], base[:, [keys.index(q) for q in r.m.FAMILIES]])
        data = extend(values, base, keys)
        assert names is None or names == list(data)
        names = list(data)
        scores[sd] = fold, np.column_stack(list(data.values()))
    return prior, scores, names, table, audit


def aggregate(shifts):
    for kind in r.KINDS:
        for n in range(r.DRAWS):
            part = [v for v in shifts if v['kind'] == kind and v['draw'] == n]
            assert len(part) == 96
            cols = 'matched units groups directions moved mobile changed high changed_high total change target'.split()
            sums = {k: sum(v[k] for v in part) for k in cols}
            maximum = {k: max(v[k] for v in part) for k in ['cov', 'mean', 'trend', 'cross', 'norm_error']}
            yield dict(kind=kind, draw=n, roles=len(part), angle=np.mean([z['angle'] for z in part]), **sums, **maximum)


def audit(tag, series, pin, source, original, check, target):
    assert __debug__ and series.isalnum() and target.isalnum() and 'F5_REVIEW' not in os.environ
    prior, f.SCORES, keys, shifts, details = gather(tag, series, pin, source, original, check)
    path = t.ROOT / target / tag
    path.mkdir(parents=True, exist_ok=True)
    note = dict(
        tag=tag,
        series=series,
        code=b.sha(Path(__file__)),
        models=pin,
        source=source,
        original=original,
        context=check,
        methods=keys,
        scores={str(sd): b.digest(x[1]) for sd, x in f.SCORES.items()},
    )
    lock = path / 'issuance.json'
    if not lock.exists():
        b.write(lock, note)
    assert b.get(lock) == note
    b.log('Issued', tag, b.sha(lock))
    m.PROTEIN, digest = b.views(tag, r.m.VARS + ('linked',))
    assert digest == r.a.AXES[tag]
    f.DATA = {sd: b.pack(tag, sd) for sd in b.SEEDS}
    with ProcessPoolExecutor(max_workers=min(20, b.THREADS), mp_context=mp.get_context('fork')) as pool:
        replies = list(pool.map(m.role, [(sd, j) for sd in b.SEEDS for j in range(16)]))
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
    assert set(REF) <= set(WATCH) <= set(keys)
    data = {sd: (f.DATA[sd], {k: f.SCORES[sd][1][:, keys.index(k)] for k in WATCH}) for sd in b.SEEDS}
    files = b.evaluate(tag, data, path, 'secondary_rotations', REF, ())
    report, tables = core.pooled(data, WATCH, REF, path)
    means = terms.mean(0)
    with (path / 'summary.tsv').open() as fp:
        for row in csv.DictReader(fp, delimiter='\t'):
            np.testing.assert_allclose([float(row[k]) for k in COLUMNS], means[keys.index(row['method'])], atol=1e-10)
    ref = t.ROOT / 'viewsReadA' / tag
    summary = ref / 'summary.tsv'
    assert b.sha(summary) == b.get(ref / 'verified.json')['files']['summary.tsv']
    with summary.open() as fp:
        old = {x['method']: x for x in csv.DictReader(fp, delimiter='\t')}
    for key in BASE:
        np.testing.assert_allclose([float(old[key][k]) for k in COLUMNS], means[keys.index(key)], atol=1e-10)
    m.WATCH = WATCH
    tables.update(
        alternatives=[dict(method=k, **dict(zip(COLUMNS, v, strict=True))) for k, v in zip(keys, means, strict=True)],
        eligibility=details,
        turnover=list(aggregate(shifts)),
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
        maps=r.DRAWS,
        assignments=len(shifts),
        cycles=len(results),
        pooled_support=report,
        match=b.sha(summary),
    )
    receipt = path / 'verified.json'
    b.write(receipt, proof)
    b.log('Closed', tag, b.sha(receipt))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('tag', choices=list(r.a.AXES))
    ap.add_argument('--series', default=r.ROOT)
    for key in ('pin', 'source', 'prior', 'context'):
        ap.add_argument('--' + key, required=True)
    ap.add_argument('--output', default='rotateReadA')
    opt = ap.parse_args()
    with threadpool_limits(1):
        audit(opt.tag, opt.series, opt.pin, opt.source, opt.prior, opt.context, opt.output)
