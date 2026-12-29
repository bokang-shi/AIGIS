"""Rebuild the double-cold figure data using public aggregate tables only."""

import argparse, csv, hashlib, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BIND = 'bindingdb'
SNAP = 'biosnap'
HEAD = 'Transfer of historical graph structure to unseen molecules and proteins'
DESCRIPTION = (
    'BindingDB measured activities and BioSNAP sampled nonreports on two prior development panels. '
    'Performance, paired changes and dependence among interaction motifs.'
)
EVIDENCE = '2eb77b28de4808454c6f0f271864aa86f1b4329b3ee4b64a8b7a27145da9e88a'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract(root, out):
    index = root / 'manifest.json'
    source = json.loads(index.read_bytes())['files']
    used = {}
    rows = []

    def one(table, tag, name, **match):
        rel = f'{table}/{tag}/{name}.tsv'
        path = root / rel
        checked = sha(path)
        assert checked == source[rel]['sha256']
        used[rel] = checked
        with path.open(encoding='utf8', newline='') as fp:
            records = list(csv.DictReader(fp, delimiter='\t'))
        assert len(records) == source[rel]['rows']
        (row,) = [x for x in records if all(x[k] == v for k, v in match.items())]
        return row

    def point(panel, tag, condition, value, lower='na', upper='na', n='na', unit='pair'):
        if lower != 'na':
            assert float(lower) <= float(value) <= float(upper)
        if n == 'na':
            n = 14928 if tag == BIND else 9766
        rows.append(
            dict(panel=panel, series=tag, condition=condition, value=value, lower=lower, upper=upper, n=n, unit=unit)
        )

    for tag in (BIND, SNAP):

        def au(key):
            return one('fixed', tag, 'summary', method=key)['auroc']

        graph = au('aligned__balanced')
        anchor = au('anchor')
        project = one('projection', tag, 'ranking', scope='all', score='raw__anchor__additive')['auc']
        actual = one('projection', tag, 'ranking', scope='all', score='raw__anchor__total')['auc']
        assert abs(float(actual) - float(anchor)) < 1.0e-6
        point('A', tag, 'history', one('additive', tag, 'summary', method='history')['auroc'])
        point('A', tag, 'support', au('support__balanced'))
        point('A', tag, 'aligned', graph)
        point('A', tag, 'anchor', anchor)
        point('A', tag, 'projection', project)
        # Use an identically replayed graph across interventions.
        assert (
            abs(float(graph) - float(one('rewire', tag, 'summary', method='relative__all__balanced')['auroc']))
            < 1.0e-11
        )
        for key, table, main, control in [
            ('occupancy', 'rewire', 'relative__all__balanced', 'relative__swapped__balanced'),
            ('global', 'fixed', 'aligned__balanced', 'global__balanced'),
            ('support', 'fixed', 'aligned__balanced', 'support__balanced'),
            ('vertex', 'fixed', 'aligned__balanced', 'constrained_mean__balanced'),
            ('maximum', 'fixed', 'aligned__balanced', 'maximal__balanced'),
        ]:
            rec = one(table, tag, 'comparisons', method=main, reference=control)
            diff = float(graph) - float(one(table, tag, 'summary', method=control)['auroc'])
            assert abs(diff - float(rec['auroc'])) < 1.0e-11
            point('B', tag, key, rec['auroc'], rec['auroc_lo'], rec['auroc_hi'])
        for key, method, ref in [
            ('perm', 'combined', 'permuted_combined'),
            ('landmark', 'combined', 'landmark'),
            ('anchor', 'add_exact_0.25', 'anchor'),
        ]:
            rec = one('additive', tag, 'comparisons', method=method, reference=ref)
            diff = float(one('additive', tag, 'summary', method=method)['auroc']) - float(
                one('additive', tag, 'summary', method=ref)['auroc']
            )
            assert abs(diff - float(rec['auroc'])) < 1.0e-11
            point('C', tag, key, rec['auroc'], rec['auroc_lo'], rec['auroc_hi'])
    for label, scope, policy in [
        ('all', 'all', 'unweighted'),
        ('four', 'four', 'unweighted'),
        ('edge', 'four', 'edge'),
        ('cluster', 'four', 'pack_cluster'),
    ]:
        x = one('repetitions', BIND, 'sensitivity', weight=policy, scope=scope, metric='concordance')
        n, unit = {
            'all': (x['cycles'], 'motif'),
            'four': (x['cycles'], 'motif'),
            'edge': (x['units'], 'edge'),
            'cluster': (int(float(x['packed_median'])), 'median_pack_size'),
        }[label]
        for field in ('anchor', 'observed', 'vertex_median'):
            point('D', field, label, x[field], n=n, unit=unit)
    out.mkdir(parents=True, exist_ok=True)
    data = out / 'plot.tsv'
    with data.open('w', encoding='utf8', newline='') as fp:
        w = csv.DictWriter(fp, list(rows[0]), delimiter='\t', lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    assert hashlib.sha256(json.dumps(used, sort_keys=True, separators=(',', ':')).encode()).hexdigest() == EVIDENCE
    card = dict(
        name=HEAD, description=DESCRIPTION, digest_of_inputs=EVIDENCE, sources=used, sha256=sha(data), rows=len(rows)
    )
    (out / 'sources.json').write_text(json.dumps(card, indent=2, sort_keys=True) + '\n', encoding='utf8', newline='\n')
    print(len(rows), 'points from', len(used), 'files', sha(data))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path, help='Path to the public evidence/km_graph folder')
    p.add_argument('--out', type=Path, default=HERE)
    opt = p.parse_args()
    extract(opt.root, opt.out)
