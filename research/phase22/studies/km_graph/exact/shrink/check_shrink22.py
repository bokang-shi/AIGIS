"""Check signatures and the arithmetic of the matched regularization controls."""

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
        anchor = base / 'rotations' / tag
        here = root / tag
        old = {r['method']: r for r in table(anchor / 'summary.tsv')}
        old.update(
            {
                r['method']: r
                for r in table(base / 'views' / tag / 'summary.tsv')
                if r['method']
                in ['functional', 'seq_functional', 'physical', 'seq_physical', 'add_functional', 'add_physical']
            }
        )
        summary = {r['method']: r for r in table(here / 'summary.tsv')}
        alt = {r['method']: r for r in table(here / 'alternatives.tsv')}
        assert len(alt) == entry['methods'] == 256
        assert len(summary) == 81 and len(table(here / 'seeds.tsv')) == 486
        assert len(table(here / 'support.tsv')) == 192
        for name, role in summary.items():
            for metric in METRICS:
                close(role[metric], alt[name][metric])
                if name in old:
                    close(role[metric], old[name][metric])
        for key, contrast in [('summary', 'comparisons'), ('whole', 'whole_contrasts')]:
            rows = {r['method']: r for r in table(here / (key + '.tsv'))}
            pairs = table(here / (contrast + '.tsv'))
            assert len(pairs) == 960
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
            assert all(left[k] == right[k] for k in ('seed', 'cell', 'training', 'receiving'))
            assert left['active'] == right['mobile']
            assert int(left['boot_min']) <= float(left['boot_mean']) <= int(left['boot_max']) <= 64
        assert sum(int(a['bytes']) for a in eligible) == entry['weight_bytes']
        mobile = sum(int(a['active']) for a in eligible)
        spread = table(here / 'dispersion.tsv')
        assert len(spread) == 21
        for row in spread:
            key = row['method']
            close(float(row['individual_error']) - float(row['ensemble_error']), row['variance'])
            assert float(row['variance']) >= 0
            terms = [key + ('' if key == 'catalogue_conditional' else '_') + str(i) for i in range(8)]
            for metric in METRICS:
                values = [float(alt[k][metric]) for k in terms]
                mean = sum(values) / 8.0
                close(mean, row[metric + '_mean'])
                close(min(values), row[metric + '_min'])
                close(max(values), row[metric + '_max'])
                close(alt[key][metric], row[metric + '_final'])
                close(float(alt[key][metric]) - mean, row[metric + '_gain'])
                assert sum(v < float(alt[key][metric]) for v in values) == int(row[metric + '_beaten'])
        for line in table(here / 'placement.tsv'):
            if line['method'].startswith('additive_'):
                close(line['concordance'], 0.5)
        allocations = table(here / 'partitions.tsv')
        checks = table(here / 'stability.tsv')
        assert len(allocations) == 624 and len(checks) == 156
        for row in checks:
            k = row['metric']
            selected = [r for r in allocations if all(r[q] == row[q] for q in ('method', 'reference', 'axis'))]
            assert len(selected) == 24 and sum(int(t['cells']) for t in selected) == 96
            assert sum(int(t['records']) for t in selected) == 6 * int(summary['anchor']['n'])
            values = sorted(float(v[k]) for v in selected)
            close(sum(values) / 24.0, row['mean'])
            close(float(alt[row['method']][k]) - float(alt[row['reference']][k]), row['mean'])
            close(values[0], row['low'])
            close((values[11] + values[12]) * 0.5, row['median'])
            close(values[-1], row['high'])
            close(sum(values[:-1]) / 23.0, row['without_best'])
            assert int(row['positive']) == sum(v > 0 for v in values)
        print(tag, len(alt), 'columns and', mobile, 'mobile training appearances, OK')
    import correction_scope22
    import landmark_interaction22

    scope = root / 'corrections.tsv'
    assert sha(scope) == record['correction_scope'] == report['derived']['corrections.tsv']['sha256']
    assert len(table(scope)) == report['derived']['corrections.tsv']['rows'] == 468
    assert scope.stat().st_size == report['derived']['corrections.tsv']['bytes']
    assert correction_scope22.report(root) == scope.read_bytes()
    contrast = root / 'landmarks.tsv'
    assert sha(contrast) == record['landmark_interactions'] == report['derived']['landmarks.tsv']['sha256']
    assert len(table(contrast)) == report['derived']['landmarks.tsv']['rows'] == 12
    assert contrast.stat().st_size == report['derived']['landmarks.tsv']['bytes']
    assert contrast.read_bytes() == landmark_interaction22.writeout(root)
    print('Verified', len(record['tables']), 'aggregate tables, 12 interactions and 468 sensitivity checks')


def private(root, record):
    for tag, entry in record['review'].items():
        model = root / 'shrinkA' / tag
        output = root / 'shrinkReadA' / tag
        assert sha(model / 'issued.json') == entry['fit'] and sha(output / 'issuance.json') == entry['scores']
        assert sha(output / 'verified.json') == entry['verification']
        lock = read(model / 'issued.json')
        assert sha(model / 'design.json') == lock['design']
        cfg = read(model / 'design.json')
        assert cfg['code'] == record['code']['shrink22.py'] and cfg['plan'] == record['code']['SHRINK.md']
        assert cfg['fit'] == entry['earlier']['source']
        assert not lock['reviewed'] and len(lock['files']) == 96
        for stem, pin in lock['files'].items():
            path = model / 'fits' / (stem + '.json')
            assert sha(path) == pin
            note = read(path)
            assert not note['held_outcomes'] and note['spec']['design'] == lock['design']
            assert len(note['coefficients']) == 126 and sha(path.with_suffix('.npz')) == note['model']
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
    assert sha(HERE.parent / 'rotations/evidence.json') == proof['ancestor']
    for name, pin in proof['code'].items():
        assert sha(HERE / name) == pin
    if opt.mode == 'public':
        folder = opt.root or HERE.parents[3] / 'evidence/km_graph/exact/shrink'
        public(folder.parent, folder, proof)
    else:
        private(opt.root or Path(os.environ['XXII']) / 'results/km_graph', proof)
