"""Check signatures and the arithmetic of the historical rank-transport study."""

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
        anchor = base / 'shrink' / tag
        here = root / tag
        old = {r['method']: r for r in table(anchor / 'summary.tsv')}
        summary = {r['method']: r for r in table(here / 'summary.tsv')}
        alt = summary
        assert entry['methods'] == 75 and len(summary) == 68 and len(table(here / 'seeds.tsv')) == 408
        assert len(table(here / 'support.tsv')) == 192
        for method in ('anchor', 'add_increment_projected', 'add_functional'):
            for metric in METRICS:
                close(old[method][metric], summary[method][metric])
        for key, contrast in [('summary', 'comparisons'), ('whole', 'whole_contrasts')]:
            rows = {r['method']: r for r in table(here / (key + '.tsv'))}
            pairs = table(here / (contrast + '.tsv'))
            assert len(pairs) == 469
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
            for axis in ('protein', 'drug'):
                mixed = int(x[axis + '_mixed'])
                assert 1 < mixed <= int(x[axis + '_panels']) <= int(x['training'])
                assert 2 * mixed <= int(x[axis + '_used']) <= int(x['training'])
                assert int(x[axis + '_comparisons']) >= mixed
                assert 0.0 < float(x[axis + '_shuffle_changed']) < 1.0
                for policy in ('static', 'relative'):
                    k = axis + '_' + policy
                    assert float(x[k + '_effective_mean']) <= mixed + 1.0e-10
                    assert 1.0 / mixed - 1.0e-10 <= float(x[k + '_peak']) <= 1.0 + 1.0e-10
        assert sum(int(x['bytes']) for x in eligible) == entry['weight_bytes']
        reversals = table(here / 'reversals.tsv')
        assert len(reversals) == 75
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
        for mode in ('combined', 'drug_donor', 'protein_donor'):
            for group in ('neither', 'drug', 'protein'):
                box = [x for x in matrix if x['mode'] == mode and x['scope'] == group]
                assert len({(x['rank'], x['support']) for x in box}) == len(box) == 9
                assert all(
                    int(x['pairs']) == sum(int(x[k]) for k in ('anchor_correct', 'anchor_wrong', 'anchor_tie'))
                    for x in box
                )
                assert sum(int(x['pairs']) for x in box) == int(rows[group]['eligible'])
        count = 0
        for row in table(here / 'placement.tsv'):
            if row['method'].endswith('_broad') and not row['method'].startswith('add_'):
                close(row['concordance'], 0.5)
                count += 1
        assert count > 0
        allocations = table(here / 'partitions.tsv')
        checks = table(here / 'stability.tsv')
        assert len(allocations) == 1248 and len(checks) == 312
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
    import votes_scope22
    import votes_concordance22

    counts = root / 'agreement.tsv'
    assert sha(counts) == record['agreement'] == report['derived']['agreement.tsv']['sha256']
    assert len(table(counts)) == report['derived']['agreement.tsv']['rows'] == 36
    assert counts.stat().st_size == report['derived']['agreement.tsv']['bytes']
    assert counts.read_bytes() == votes_concordance22.table(root)

    scope = root / 'corrections.tsv'
    assert sha(scope) == record['correction_scope'] == report['derived']['corrections.tsv']['sha256']
    assert len(table(scope)) == report['derived']['corrections.tsv']['rows'] == 468
    assert scope.stat().st_size == report['derived']['corrections.tsv']['bytes']
    assert votes_scope22.report(root) == scope.read_bytes()
    print('Verified', len(record['tables']), 'tables and 468 multiplicity checks')


def private(root, record):
    for tag, entry in record['review'].items():
        model = root / 'votesA' / tag
        output = root / 'votesReadA' / tag
        assert sha(model / 'issued.json') == entry['fit'] and sha(output / 'issuance.json') == entry['scores']
        assert sha(output / 'verified.json') == entry['verification']
        lock = read(model / 'issued.json')
        assert sha(model / 'design.json') == lock['design']
        cfg = read(model / 'design.json')
        assert cfg['code'] == record['code']['votes22.py'] and cfg['plan'] == record['code']['VOTES.md']
        assert cfg['fit'] == entry['earlier']['source']
        assert not lock['reviewed'] and len(lock['files']) == 96
        for stem, pin in lock['files'].items():
            path = model / 'fits' / (stem + '.json')
            assert sha(path) == pin
            note = read(path)
            assert not note['held_outcomes'] and note['spec']['design'] == lock['design']
            assert len(note['state']) == 9 and sha(path.with_suffix('.npz')) == note['model']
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
    assert sha(HERE.parent / 'shrink/evidence.json') == proof['ancestor']
    for name, pin in proof['code'].items():
        assert sha(HERE / name) == pin
    if opt.mode == 'public':
        folder = opt.root or HERE.parents[3] / 'evidence/km_graph/exact/votes'
        public(folder.parent, folder, proof)
    else:
        private(opt.root or Path(os.environ['XXII']) / 'results/km_graph', proof)
