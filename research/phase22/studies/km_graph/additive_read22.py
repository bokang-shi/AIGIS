"""Review the historical-only additive scores after complete receipt validation."""

import argparse, os, csv
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
import additive22 as study
import bridge_review22 as first
from report22 import prior, ARCHIVE

b, t, v = study.b, study.t, study.v
METHODS = study.ARMS + study.INTER


def additions(base, q):
    output = {'anchor': base, **q}
    output['raw_combined'] = q['landmark'] + q['raw']
    output['permuted_combined'] = q['landmark'] + q['permuted']
    for key in ('history', 'averaged', 'exact', 'permuted', 'raw', 'landmark', 'combined'):
        for w in (0.25, 1.0):
            output[f'add_{key}_{w:g}'] = base + w * q[key]
    assert all(x.shape == base.shape and np.isfinite(x).all() for x in output.values())
    return output


def review(tag, series, target, pin):
    assert __debug__ and 'F5_REVIEW' not in os.environ and target.isalnum() and series.isalnum()
    folder = t.ROOT / series / tag
    assert b.sha(folder / 'issued.json') == pin
    doc = b.get(folder / 'issued.json')
    assert doc['cohort'] == tag and not doc['reviewed'] and len(doc['slots']) == 96
    assert doc['design'] == b.sha(folder / 'design.json') and b.get(folder / 'design.json') == study.config(tag)
    previous, names, anchor, _, expected = prior(tag)
    hist = {}
    sources = []
    evidence = {}
    for sd in b.SEEDS:
        z = b.pack(tag, sd)
        n = len(z['y'])
        count = np.zeros(n, 'i4')
        allscores = np.full((n, len(METHODS)), np.nan)
        np.testing.assert_array_equal(z['fold'], previous['fold' + str(sd)])
        for cell in range(16):
            i, j = b.cut(z['fold'], cell)
            b.disjoint(z, i, j)
            stem = f'{sd}_{cell:02d}'
            f = folder / 'fits' / stem
            assert b.sha(f.with_suffix('.json')) == doc['slots'][stem]
            note = b.get(f.with_suffix('.json'))
            assert not note['application_labels'] and note['predictions'] == b.sha(f.with_suffix('.npz'))
            assert note['cfg'] == dict(
                sd=sd,
                cell=cell,
                seed=sd * 713 + cell * 2141,
                fit=b.digest(i),
                test=b.digest(j),
                training=b.digest(z['y'][i]),
                settings=doc['design'],
            )
            measurements = b.array(f.with_suffix('.npz'))
            scores = measurements.pop('values')
            assert note['scores'] == b.digest(scores) and scores.shape == (len(j), len(METHODS))
            assert note['models'] == {k: b.digest(p) for k, p in measurements.items()}

            for axis, header in [('drug', 'drug'), ('t', 'protein')]:
                assert set(measurements[header]).issubset(set(z[axis][i]))
                assert not np.intersect1d(measurements[header], z[axis][j]).size
            for family in ('history', 'landmark'):
                drug = scores[:, METHODS.index(family + '_d')]
                prot = scores[:, METHODS.index(family + '_t')]
                t.exact(drug[None, :], z['drug'][j])
                t.exact(prot[None, :], z['t'][j])
                assert np.ptp(scores[:, METHODS.index(family)] - drug - prot) < 1.0e-7
            for role, card in zip(np.unique(z['fold'][i]), note['bank'], strict=True):
                left, right = b.cut(z['fold'][i], int(role))
                train = i[left]
                apply = i[right]
                b.disjoint(z, train, apply)
                b.disjoint(z, train, j)
                b.disjoint(z, apply, j)
                assert card == dict(
                    role=int(role),
                    fit=b.digest(train),
                    applied=b.digest(apply),
                    labels=b.digest(z['y'][train]),
                    training=len(train),
                    receiving=len(apply),
                )

            sources.append(
                dict(
                    seed=sd,
                    cell=cell,
                    reference=len(i),
                    query=len(j),
                    receiving_drugs=len(np.unique(z['drug'][j])),
                    receiving_proteins=len(np.unique(z['t'][j])),
                    receiving_chemical_overlap=0,
                    receiving_protein_overlap=0,
                    bytes=note['size'],
                    seconds=note['seconds'],
                    **note['measure'],
                )
            )
            count[j] += 1
            allscores[j] = scores
        assert np.all(count == 1) and np.isfinite(allscores).all()
        data = additions(previous[str(sd)][:, names.index(anchor)], dict(zip(METHODS, allscores.T, strict=True)))
        hist[str(sd)] = b.digest(np.column_stack(list(data.values())))
        evidence[sd] = z, data
    keys = list(evidence[b.SEEDS[0]][1])
    refs = [
        'anchor',
        'policy',
        'rate',
        'history',
        'landmark',
        'weighted',
        'averaged',
        'raw_combined',
        'permuted_combined',
        'exact',
        'permuted',
        'add_permuted_0.25',
        'add_permuted_1',
    ]
    assert all(k in keys for k in refs)
    root = t.ROOT / target / tag
    root.mkdir(exist_ok=True, parents=True)
    label = root / 'issued.json'
    specs = dict(
        tag=tag,
        models=pin,
        design=doc['design'],
        code=b.sha(Path(__file__)),
        input=ARCHIVE[tag][1],
        responses=hist,
        arms=keys,
        references=refs,
        expected=expected,
        cohort=n,
        anchor=anchor,
    )
    if not label.exists():
        b.write(label, specs)
    assert b.get(label) == specs
    b.log('Issued', tag, len(keys), b.sha(label))
    files = b.evaluate(tag, evidence, root, 'historical_additive', refs, keys)
    report, tables = first.pooled(evidence, keys, refs, root)
    tables.update(eligibility=sources)
    for name, rows in tables.items():
        dest = root / (name + '.tsv')
        b.table(dest, rows)
        files[dest.name] = b.sha(dest)
    with (root / 'summary.tsv').open() as f:
        points = {r['method']: r for r in csv.DictReader(f, delimiter='\t')}
    assert abs(float(points['anchor']['auroc']) - expected) < 1.0e-6
    for arm in ('landmark', 'history'):
        assert abs(float(points[arm + '_d']['within_drug']) - 0.5) < 1.0e-8
        assert abs(float(points[arm + '_t']['within_protein']) - 0.5) < 1.0e-8
    record = dict(
        tag=tag,
        policy='development',
        names=len(keys),
        cells=96,
        weights_bytes=sum(q['bytes'] for q in sources),
        source=pin,
        locked=b.sha(label),
        queries=n,
        anchor=anchor,
        baseline=expected,
        files=files,
        pooled_support=report,
    )
    b.write(root / 'verified.json', record)
    b.log('Closed', tag, b.sha(root / 'verified.json'))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('tag', choices=list(study.AXES))
    ap.add_argument('series')
    ap.add_argument('target')
    ap.add_argument('--seal', required=True)
    arg = ap.parse_args()
    with threadpool_limits(1):
        review(arg.tag, arg.series, arg.target, arg.seal)
