"""Derive plotting inputs from aggregate files with exact digest checks."""

import argparse, csv, json, hashlib
from pathlib import Path

NAMES = {'Komet': 'Komet', 'B_both_full': 'B correction', 'graph_walk': 'Graph', 'dual_walk': 'Graph + reciprocal'}
GROUP = {'below_015': 'Below .15', '015_to_below_045': '.15 to < .45', '045_or_above': '.45 or above', 'all': 'Total'}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run(root, out):
    proof = json.loads((root / 'manifest.json').read_bytes())
    files = {}
    assert proof['retrospective']

    def read(key):
        file = root / (key + '.tsv')
        assert sha(file) == proof['files'][file.name]['sha256']
        files[file.name] = sha(file)
        with file.open(encoding='utf-8', newline='') as f:
            return list(csv.DictReader(f, delimiter='\t'))

    base = {(r['method'], r['similarity']): r for r in read('scores')}
    effects = {
        r['method']: r for r in read('effects') if r['metric'] == 'local_graph' and r['similarity'] == 'below_015'
    }
    omit = {r['method']: r for r in read('omissions') if r['metric'] == 'local_graph'}
    group = {(r['similarity'], r['term']): r for r in read('accounting') if r['method'] == 'graph_walk'}
    output = {}
    for name, label in NAMES.items():
        detail = base[name, 'below_015']
        assert [
            int(detail[x]) for x in ('proteins', 'pairs', 'reports', 'quota', 'reference_budget', 'graph_budget')
        ] == [155, 1384, 390, 422, 8, 175]
        cols = ['threshold_calls', 'threshold_reports', 'local_reference', 'local_graph', 'local_proportional']
        rec = {k: float(detail[k]) for k in cols}
        rec['label'] = label
        if name != 'Komet':
            e = effects[name]
            l = omit[name]
            assert int(l['omissions']) == 155 and int(e['draws']) == 4096 and int(e['comparisons']) == 126
            assert (
                float(l['observed'])
                == float(e['difference'])
                == rec['local_graph'] - float(base['Komet', 'below_015']['local_graph'])
            )
            rec['effect'] = {k: float(e[k]) for k in ('difference', 'lo', 'hi', 'simultaneous_lo', 'simultaneous_hi')}
            rec['deletion_range'] = [float(l['low']), float(l['high'])]
        output[name] = rec
    changes = []
    for code, label in GROUP.items():
        terms = {k: float(group[code, k]['change']) for k in ('within_order', 'opportunity', 'total')}
        assert terms['within_order'] + terms['opportunity'] == terms['total']
        if code != 'all':
            assert (
                float(base['graph_walk', code]['global_reports']) - float(base['Komet', code]['global_reports'])
                == terms['total']
            )
        changes.append(dict(label=label, **terms))
    assert sum(r['total'] for r in changes[:-1]) == changes[-1]['total'] == 50
    out.mkdir(parents=True, exist_ok=True)
    doc = out / 'plot.json'
    doc.write_bytes((json.dumps(dict(records=output, allocation=changes), indent=2) + '\n').encode())
    signed = dict(manifest=sha(root / 'manifest.json'), files=files, plot=sha(doc))
    (out / 'sources.json').write_bytes((json.dumps(signed, indent=2, sort_keys=True) + '\n').encode())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('distance', type=Path)
    p.add_argument('--out', type=Path, required=True)
    opt = p.parse_args()
    run(opt.distance, opt.out)
