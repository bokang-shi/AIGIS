"""Check signatures and the arithmetic of the secondary catalogue rotation controls."""

from pathlib import Path
import argparse, hashlib, json, csv, os

HERE = Path(__file__).resolve().parent
METRICS = ('auroc', 'ap', 'within_drug', 'pairs_drug', 'within_protein', 'pairs_protein')


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def table(path):
    with path.open(encoding='utf8', newline='') as f:
        return list(csv.DictReader(f, delimiter='\t'))


def close(x, y):
    assert abs(float(x) - float(y)) < 1e-11, (x, y)


def public(base, root, record):
    report = read(root / 'manifest.json')
    assert sha(HERE / 'evidence.json') == report['proof'] and sha(root / 'README.md') == report['readme']
    assert set(report['files']) == set(record['tables'])
    for name, pin in record['tables'].items():
        file = root / name
        info = report['files'][name]
        assert (
            sha(file) == pin == info['sha256']
            and file.stat().st_size == info['bytes']
            and len(table(file)) == info['rows']
        )
    for tag, entry in record['review'].items():
        anchor = base / 'views' / tag
        here = root / tag
        old = {r['method']: r for r in table(anchor / 'summary.tsv')}
        summary = {r['method']: r for r in table(here / 'summary.tsv')}
        alt = {r['method']: r for r in table(here / 'alternatives.tsv')}
        assert len(alt) == entry['methods'] == 129
        assert len(summary) == 32 and len(table(here / 'seeds.tsv')) == 192
        assert len(table(here / 'support.tsv')) == 192
        for name, role in summary.items():
            for metric in METRICS:
                close(role[metric], alt[name][metric])
                if name in old:
                    close(role[metric], old[name][metric])
        for key, contrast in [('summary', 'comparisons'), ('whole', 'whole_contrasts')]:
            rows = {r['method']: r for r in table(here / (key + '.tsv'))}
            pairs = table(here / (contrast + '.tsv'))
            assert len(pairs) == 310
            for item in pairs:
                left, right = rows[item['method']], rows[item['reference']]
                for metric in METRICS:
                    value = float(item[metric])
                    close(float(left[metric]) - float(right[metric]), value)
                    assert float(item[metric + '_lo']) <= value <= float(item[metric + '_hi'])
                    if key == 'summary':
                        assert 0 <= int(item[metric + '_positive']) <= 6
        eligible = table(here / 'eligibility.tsv')
        assert len(eligible) == 96 and max(float(row['drift']) for row in eligible) < 1e-7
        for left, right in zip(eligible, table(anchor / 'eligibility.tsv'), strict=True):
            assert all(left[k] == right[k] for k in ('seed', 'cell', 'mobile', 'receiving'))
            assert left['training'] == right['rows']
        mobile = sum(int(row['mobile']) for row in eligible)
        controls = table(here / 'turnover.tsv')
        assert len(controls) == entry['maps'] * 5
        for row in controls:
            assert int(row['mobile']) == mobile and int(row['roles']) == 96
            assert int(row['changed']) <= mobile and int(row['changed_high']) <= int(row['high']) <= mobile
            assert float(row['cov']) < 2e-8 and float(row['mean']) < 2e-8
            if row['kind'] != 'free':
                assert float(row['trend']) < 2e-6
            if row['kind'] == 'conditional':
                assert float(row['cross']) < 2e-8
            if row['kind'].endswith('size') and int(row['matched']) == 96:
                assert abs(float(row['target']) - float(row['change'])) < 1e-5
        print(tag, len(alt), 'columns and', mobile, 'mobile training appearances, OK')
    print('Verified', len(record['tables']), 'aggregate tables')


def private(root, record):
    for tag, entry in record['review'].items():
        model = root / 'rotateA' / tag
        output = root / 'rotateReadA' / tag
        assert sha(model / 'issued.json') == entry['fit'] and sha(output / 'issuance.json') == entry['scores']
        assert sha(output / 'verified.json') == entry['verification']
        lock = read(model / 'issued.json')
        assert sha(model / 'design.json') == lock['design']
        cfg = read(model / 'design.json')
        assert cfg['code'] == record['code']['rotation22.py'] and cfg['plan'] == record['code']['ROTATE.md']
        assert cfg['fit'] == entry['earlier']['source']
        assert not lock['reviewed'] and len(lock['files']) == 96
        for stem, pin in lock['files'].items():
            path = model / 'fits' / (stem + '.json')
            assert sha(path) == pin
            note = read(path)
            assert not note['held_outcomes'] and note['spec']['design'] == lock['design']
            assert len(note['coefficients']) == 82 and len(note['shifts']) == 40
        verified = read(output / 'verified.json')
        assert verified['locked'] == entry['scores'] and verified['source'] == entry['fit']
        assert read(output / 'issuance.json')['scores'] == entry['score_digests']
        for key, pin in verified['files'].items():
            assert sha(output / key) == record['tables'][tag + '/' + key] == pin
        print(tag, 'verified protected model receipts and summaries')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['public', 'private'])
    parser.add_argument('--root', type=Path)
    opt = parser.parse_args()
    assert __debug__
    proof = read(HERE / 'evidence.json')
    assert sha(HERE.parent / 'evidence.json') == proof['ancestor']
    for name, pin in proof['code'].items():
        assert sha(HERE / name) == pin
    if opt.mode == 'public':
        folder = opt.root or HERE.parents[3] / 'evidence/km_graph/exact/rotations'
        public(folder.parent, folder, proof)
    else:
        private(opt.root or Path(os.environ['XXII']) / 'results/km_graph', proof)
