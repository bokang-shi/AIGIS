"""Verify exact-kernel public evidence and optional protected receipts."""

import argparse, csv, hashlib, json, os
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sha(path):
    with path.open('rb') as fp:
        return hashlib.file_digest(fp, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open('r', encoding='utf8', newline='') as fp:
        return list(csv.DictReader(fp, delimiter='\t'))


def checks(root, tag):
    indicators = ('auroc', 'ap', 'within_drug', 'pairs_drug', 'within_protein', 'pairs_protein')
    values = {}
    for key in ('product', 'views'):
        base = root / key / tag
        table = {r['method']: r for r in rows(base / 'summary.tsv')}
        values[key] = table
        for line in rows(base / 'comparisons.tsv'):
            a, b = table[line['method']], table[line['reference']]
            for k in indicators:
                effect = float(line[k])
                assert abs(float(a[k]) - float(b[k]) - effect) < 1.0e-11
                assert float(line[k + '_lo']) <= effect <= float(line[k + '_hi'])
                assert 0 <= int(line[k + '_positive']) <= 6
        assert len(rows(base / 'seeds.tsv')) == 6 * len(table)
        support = rows(base / 'support.tsv')
        assert len(support) == 192
        assert sum(int(i['rows']) for i in support if i['axis'] == 'drug') == 6 * int(table['anchor']['n'])
    for x, y in [('anchor', 'anchor'), ('main', 'full'), ('annotation', 'catalogue')]:
        for k in indicators:
            assert abs(float(values['product'][x][k]) - float(values['views'][y][k])) < 1.0e-12
    active = rows(root / 'product' / tag / 'geometry.tsv')
    assessment = rows(root / 'views' / tag / 'eligibility.tsv')
    assert len(active) == len(assessment) == 96
    for u, v in zip(active, assessment, strict=True):
        assert (u['seed'], u['cell'], u['mobile_kept'], u['mobile_directions']) == (
            v['seed'],
            v['cell'],
            v['mobile'],
            v['directions'],
        )
        assert float(u['imbalance']) < 1.0e-7 and float(v['drift']) < 1.0e-6
    for out in rows(root / 'views' / tag / 'turnover.tsv'):
        if out['kind'] == 'strict':
            assert int(out['exposure_shift']) == 0
        for suffix in ('all', 'top', 'mobile', 'mobile_top'):
            assert int(out[suffix + '_changed']) <= int(out[suffix + '_moved']) <= int(out[suffix + '_rows'])
    return len(values['product']), len(values['views'])


def verify(mode, root):
    assert __debug__
    proof = read(HERE / 'evidence.json')
    for name, pin in proof['code'].items():
        assert sha(HERE / name) == pin, name
    prior = read(HERE.parent / 'proof.json')
    for name, pin in proof['dependencies'].items():
        if name.startswith('komet/'):
            path = HERE.parents[1] / name
            assert sha(path) == pin, name
        else:
            entry = prior['scripts'][name]
            assert entry.get('original_sha256', entry['sha256']) == pin
            assert sha(HERE.parent / name) == entry['sha256'], name
    if mode == 'public':
        index = read(root / 'manifest.json')
        assert sha(HERE / 'evidence.json') == index['proof'] and sha(root / 'README.md') == index['readme']
        assert set(index['files']) == set(proof['tables'])
        for name, info in index['files'].items():
            path = root / name
            assert sha(path) == info['sha256'] == proof['tables'][name]
            assert path.stat().st_size == info['bytes'] and len(rows(path)) == info['rows']
        for tag in ('bindingdb', 'biosnap'):
            print(tag, checks(root, tag), 'ordinary forecast arms')
        print('Verified', len(index['files']), 'tables including paired effects, degree matching and role counts')
    else:
        for label, item in proof['review'].items():
            pane = root / label
            card = read(pane / 'verified.json')
            assert sha(pane / 'verified.json') == item['verification']
            assert sha(pane / 'issuance.json') == card['locked'] == item['scores']
            assert card['source'] == item['fit'] and card['policy'] == 'development'
            for name, pin in card['files'].items():
                assert sha(pane / name) == pin
            study = root / item['source']
            assert sha(study / 'issued.json') == item['fit']
            models = read(study / 'issued.json')
            assert not models['reviewed'] and len(models['files']) == 96
            assert sha(study / 'design.json') == models['design']
            total = 0
            for key, h in models['files'].items():
                entry = study / 'fits' / (key + '.json')
                path = study / 'fits' / (key + '.npz')
                assert sha(entry) == h and sha(path) == read(entry)['model']
                total += path.stat().st_size
            assert total == card['weights_bytes'] == item['bytes']
            print(label, total, 'bytes in 96 verified role operators')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('public', 'private'))
    p.add_argument('--root', type=Path)
    args = p.parse_args()
    if args.root is not None:
        loc = args.root
    elif args.mode == 'private':
        loc = Path(os.environ['XXII']) / 'results/km_graph'
    else:
        loc = HERE.parents[2] / 'evidence/km_graph/exact'
    verify(args.mode, loc)
