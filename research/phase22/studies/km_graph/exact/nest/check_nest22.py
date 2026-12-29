"""Check signatures and the arithmetic of the nested response-transport study."""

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
        anchor = base / 'votes' / tag
        here = root / tag
        old = {r['method']: r for r in table(anchor / 'summary.tsv')}
        summary = {r['method']: r for r in table(here / 'summary.tsv')}
        alt = summary
        assert entry['methods'] == 89 and len(summary) == 82 and len(table(here / 'seeds.tsv')) == 492
        assert len(table(here / 'support.tsv')) == 192
        for method in ('anchor', 'add_rank', 'add_protein_support', 'add_increment_projected'):
            for metric in METRICS:
                close(old[method][metric], summary[method][metric])
        for key, contrast in [('summary', 'comparisons'), ('whole', 'whole_contrasts')]:
            rows = {r['method']: r for r in table(here / (key + '.tsv'))}
            pairs = table(here / (contrast + '.tsv'))
            assert len(pairs) == 648
            for item in pairs:
                left, right = rows[item['method']], rows[item['reference']]
                for metric in METRICS:
                    value = float(item[metric])
                    close(float(left[metric]) - float(right[metric]), value)
                    assert float(item[metric + '_lo']) <= value <= float(item[metric + '_hi'])
                    if key == 'summary':
                        assert 0 <= int(item[metric + '_positive']) <= 6
        eligible = table(here / 'eligibility.tsv')
        assert len(eligible) == 96
        for x, y in zip(eligible, table(anchor / 'eligibility.tsv'), strict=True):
            assert all(x[q] == y[q] for q in ('seed', 'cell', 'training', 'receiving'))
            assert int(x['inside']) == 9 and int(x['recovered']) == int(x['training'])
            assert 0 < int(x['source_min']) <= int(x['source_max']) < int(x['training'])
            for axis in ('protein', 'drug'):
                count = int(x[axis + '_mixed'])
                assert 0 < count <= int(x['training']) / 2
                assert int(x[axis + '_pairs']) >= count
        assert sum(int(x['bytes']) for x in eligible) == entry['weight_bytes']
        reversals = table(here / 'reversals.tsv')
        assert len(reversals) == 126
        support = table(here / 'support.tsv')
        opportunities = {
            'drug': sum(int(x['pairs']) for x in support if x['axis'] == 'drug'),
            'protein': sum(int(x['pairs']) for x in support if x['axis'] == 't'),
        }
        for name in sorted({x['method'] for x in reversals}):
            rows = {x['scope']: x for x in reversals if x['method'] == name}
            assert set(rows) == {'neither', 'drug', 'protein'}
            total = sum(int(x['eligible']) for x in rows.values())
            assert all(int(x['all_pairs']) == total for x in rows.values())
            for k, x in rows.items():
                assert float(x['lost']) + float(x['corrected']) <= int(x['eligible'])
                assert int(x['cells_positive']) + int(x['cells_negative']) <= 96
                if k == 'neither':
                    continue
                assert int(x['eligible']) == opportunities[k]
                metric = 'pairs_' + k
                close(float(summary[name][metric]) - float(summary['anchor'][metric]), x['cell_average'])
            close(
                sum(float(x['pooled_share']) for x in rows.values()),
                float(summary[name]['auroc']) - float(summary['anchor']['auroc']),
            )
        matrix = table(here / 'concordance.tsv')
        assert len(matrix) == 81
        for mode in ('response_history', 'ordinal_history', 'response_shuffle'):
            for group in ('neither', 'drug', 'protein'):
                box = [x for x in matrix if x['mode'] == mode and x['scope'] == group]
                assert len({(x['left'], x['right']) for x in box}) == len(box) == 9
                assert all(
                    int(x['pairs']) == sum(int(x[k]) for k in ('anchor_correct', 'anchor_wrong', 'anchor_tie'))
                    for x in box
                )
                assert sum(int(x['pairs']) for x in box) == int(rows[group]['eligible'])
        allocations = table(here / 'partitions.tsv')
        checks = table(here / 'stability.tsv')
        assert len(allocations) == 2304 and len(checks) == 576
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
        print(tag, len(alt), 'columns and', len(eligible), 'roles, OK')
    import nest_scope22
    import nest_concordance22

    import nest_mechanism22

    mechanism = root / 'mechanism.tsv'
    assert sha(mechanism) == record['mechanism'] == report['derived']['mechanism.tsv']['sha256']
    assert len(table(mechanism)) == report['derived']['mechanism.tsv']['rows'] == 72
    assert mechanism.stat().st_size == report['derived']['mechanism.tsv']['bytes']
    assert mechanism.read_bytes() == nest_mechanism22.diagnostic(root)
    counts = root / 'agreement.tsv'
    assert sha(counts) == record['agreement'] == report['derived']['agreement.tsv']['sha256']
    assert len(table(counts)) == report['derived']['agreement.tsv']['rows'] == 36
    assert counts.stat().st_size == report['derived']['agreement.tsv']['bytes']
    assert counts.read_bytes() == nest_concordance22.table(root)

    scope = root / 'corrections.tsv'
    assert sha(scope) == record['correction_scope'] == report['derived']['corrections.tsv']['sha256']
    assert len(table(scope)) == report['derived']['corrections.tsv']['rows'] == 504
    assert scope.stat().st_size == report['derived']['corrections.tsv']['bytes']
    assert nest_scope22.report(root) == scope.read_bytes()
    print(
        'Verified', len(record['tables']), 'tables, 504 corrected and 72 raw multiplicity checks, and 36 agreement rows'
    )


def private(root, record):
    for tag, entry in record['review'].items():
        model = root / 'nestA' / tag
        output = root / 'nestReadA' / tag
        assert sha(model / 'issued.json') == entry['fit'] and sha(output / 'issuance.json') == entry['scores']
        assert sha(output / 'verified.json') == entry['verification']
        lock = read(model / 'issued.json')
        assert sha(model / 'design.json') == lock['design']
        cfg = read(model / 'design.json')
        assert cfg['code'] == record['code']['nest22.py'] and cfg['plan'] == record['code']['NEST.md']
        assert cfg['fit'] == entry['earlier']['source']
        assert not lock['reviewed'] and len(lock['files']) == 96
        for stem, pin in lock['files'].items():
            path = model / 'fits' / (stem + '.json')
            assert sha(path) == pin
            note = read(path)
            assert not note['held_outcomes'] and note['spec']['design'] == lock['design']
            assert (
                len(note['state']) == 28
                and len(note['panels']) == 10
                and sha(path.with_suffix('.npz')) == note['model']
            )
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
    assert sha(HERE.parent / 'votes/evidence.json') == proof['ancestor']
    for name, pin in proof['code'].items():
        assert sha(HERE / name) == pin
    if opt.mode == 'public':
        folder = opt.root or HERE.parents[3] / 'evidence/km_graph/exact/nest'
        public(folder.parent, folder, proof)
    else:
        private(opt.root or Path(os.environ['XXII']) / 'results/km_graph', proof)
