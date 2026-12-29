"""Run the signed development grader in slices of estimators to cap peak RAM.

Within a slice the entire cohort and all comparators are present. Training and
calibration are not part of this command. Check against an unsliced run with
the same issued scores before using it for the larger panels.
"""
from grade22 import HERE, PREV, ROOT, old, ev, np, json, csv, sys, setup, build, reversals
from pathlib import Path
from tempfile import TemporaryDirectory
import gc

GRADER = 'bd680eb2beca47d265ade1ea6e86ef552d601d16e4deec161931b68d9d3ee224'
BATCH = 40


def slices(scores, refs):
    anchor = [k for k in scores if k in {'aigis_D', 'ppb3_refit', 'caster', *refs} or k == next(iter(scores))]
    rest = [k for k in scores if k not in anchor]
    for start in range(0, max(1, len(rest)), BATCH):
        include = set(rest[start:start + BATCH])
        if start == 0:
            include.update(anchor)
        yield {k: x for k, x in scores.items() if k in anchor or k in include}, include


def bounded(dst, a, scores, ext, refs):
    parts = {k: [] for k in ('absolute', 'rectangles', 'paired', 'opposite')}
    spec = {'absolute': ('task', 'method'), 'rectangles': ('group', 'method'),
            'paired': ('test', 'model'), 'opposite': ('group', 'unit', 'ref', 'model')}
    position = {k: i for i, k in enumerate(scores)}
    for j, (data, include) in enumerate(slices(scores, refs)):
        with TemporaryDirectory(dir=dst) as scratch:
            _, paired, rect = ev.score(Path(scratch), a, data, ext, refs)
            with (Path(scratch)/'absolute.tsv').open(encoding='utf8') as f:
                info = list(csv.DictReader(f, delimiter='\t'))
        rev = reversals(a, data, refs)
        for name, records in (('absolute', info), ('rectangles', rect), ('paired', paired), ('opposite', rev)):
            field = spec[name][-1]
            parts[name].extend(row for row in records if row[field] in include)
        print('BLOCK', j, len(include), flush=True)
        gc.collect()
    for name, records in parts.items():
        *keys, field = spec[name]
        group = lambda row: tuple(row[k] for k in keys)
        order = dict.fromkeys(group(row) for row in records)
        order = dict(zip(order, range(len(order))))
        records.sort(key=lambda row: (order[group(row)], position[row[field]]))
        assert set(row[field] for row in records) == set(scores)
    files = {name+'.tsv': ev.export(dst, name, records) for name, records in parts.items()}
    return files, parts['paired'], parts['rectangles']


def main():
    label, *tags = sys.argv[1:]
    dst = ROOT/label
    dst.mkdir(exist_ok=True, parents=True)
    assert not (dst/'signed.json').exists()
    models, prior, archive = setup(tags)
    a, q, olddata, ext = old.load_inputs()
    ix = a['i'], a['j']
    with np.load(HERE/'grade_cells.npz') as z:
        assert np.array_equal(z['i'], ix[0]) and np.array_equal(z['j'], ix[1])
    out = build(models, prior, ix)
    scores = {k:v[ix] for k,v in olddata.items()}
    scores.update(out)
    controls = ['choice', 'paired', 'moleculeV']
    if 'tree_coupled' in scores:
        controls.extend(k for k in ('tree_coupled','tree_permuted','tree_scrambled') if k in scores)
    print('EVALUATING', tags, len(scores), flush=True)
    assert old.sha(HERE/'grade22.py') == GRADER
    del prior, models, olddata
    gc.collect()
    files, paired, rect = bounded(dst, a, scores, ext, controls)
    with (old.M/'atlas/endpoints/rect.tsv').open() as f:
        files['external.tsv'] = ev.export(dst,'external',list(csv.DictReader(f, delimiter='\t')))
    earlier = {k:old.sha(PREV/f'review_3/{k}') for k in ('review.json','signed.json')}
    hist = list(csv.DictReader((PREV/'review_3/absolute.tsv').open(), delimiter='\t'))
    compare = {(v['test'], v['model']): v['auc'] for v in paired}
    for row in hist:
        key = row['task'], row['method']
        if key in compare:
            assert abs(compare[key] - float(row['auc'])) < 1.e-10, key
    important = []
    for label in ('query_mixed','query_Kd','query_Ki','query_IC50','protein_mixed','protein_Kd',
                  'protein_IC50','protein_Ki','query_same_paper_Kd','protein_different_scaffold'):
        rows = sorted([v for v in paired if v['test']==label and v['ref'].startswith('avg_')],
                      key=lambda v:-v['auc'])
        print(label, rows[0]['rows'], round(rows[0]['reference'],5),
              ' '.join(v['model']+' '+str(round(v['auc'],6)) for v in rows[:3]), flush=True)
        important += rows
    files['atlas.tsv'] = ev.export(dst,'atlas',important)
    rows = sorted([v for v in rect if v['group']=='all'],key=lambda v:-v['macro_drug_pair'])
    print('reversal', [(v['method'], round(v['macro_drug_pair'],6)) for v in rows[:4]])
    card = dict(files=files, reference=old.sha(ROOT/'history.json'), sources=archive, old=earlier,
                driver=old.sha(Path(__file__)), parent=GRADER, batch=BATCH, strict_repeat=True, development=True)
    (dst/'signed.json').write_text(json.dumps(card, sort_keys=True, indent=2)+'\n')
    print('SIGNED', old.sha(dst/'signed.json'))


if __name__ == '__main__':
    main()
