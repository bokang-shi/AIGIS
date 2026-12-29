"""Verify graph outcomes, budget arithmetic and interval widths with the standard library."""

import csv, hashlib, json, argparse
from pathlib import Path


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def table(p):
    with p.open('r', encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f, delimiter='\t'))


def near(a, b):
    assert abs(float(a) - float(b)) < 1e-8, (a, b)


def run(folder, upstream):
    assert __debug__
    proof = json.loads((folder / 'receipt.json').read_bytes())
    assert proof['development_only'] and proof['exploratory'] and proof['draws'] == 4096
    assert sha(folder / 'receptor_distance22.py') == proof['source']
    for key, meta in proof['files'].items():
        file = folder / key
        assert sha(file) == meta['sha256'] and len(table(file)) == meta['rows']
    for key in ['summary', 'subgroups']:
        assert sha(upstream / (key + '.tsv')) == proof['inputs'][key]
    old = {(r['method'], r['stratum']): r for r in table(upstream / 'subgroups.tsv') if r['axis'] == 'affinity'}
    previous = {r['method']: r for r in table(upstream / 'summary.tsv')}
    rows = table(folder / 'scores.tsv')
    data = {(r['method'], r['similarity']): r for r in rows}
    methods = ['Komet', 'B_both_full', 'graph_walk', 'dual_walk']
    levels = ['below_015', '015_to_below_045', '045_or_above']
    assert len(data) == len(rows) == 12
    for name in methods:
        selected = [data[name, x] for x in levels]
        for field, value in [
            ('pairs', 5340),
            ('proteins', 436),
            ('reports', 2578),
            ('quota', 1629),
            ('global_calls', 1629),
            ('global_reports', previous[name]['reports_1629']),
            ('threshold_calls', previous[name]['calls']),
            ('threshold_reports', previous[name]['tp']),
        ]:
            near(sum(float(x[field]) for x in selected), value)
        for label in levels:
            now = data[name, label]
            original = old[name, label]
            for a, b in [
                ('threshold_calls', 'calls'),
                ('threshold_reports', 'reports'),
                ('threshold_recall', 'recall'),
                ('reports', 'positive'),
                ('pairs', 'n'),
                ('proteins', 'receptors'),
                ('connectivities', 'connectivity'),
                ('auc', 'auc'),
                ('ap', 'ap'),
            ]:
                near(now[a], original[b])
            near(now['at_' + name], now['global_reports'])
            near(now['at_Komet'], now['local_reference'])
            if name == 'graph_walk':
                near(now['local_graph'], now['threshold_reports'])
            # Increasing opportunity cannot lose a recovered report or add more reports than calls.
            capacities = [(float(data[owner, label]['global_calls']), float(now['at_' + owner])) for owner in methods]
            capacities.extend(
                [
                    (float(now[k]), float(now[m]))
                    for k, m in [
                        ('quota', 'local_proportional'),
                        ('graph_budget', 'local_graph'),
                        ('threshold_calls', 'threshold_reports'),
                    ]
                ]
            )
            capacities.extend([(0.0, 0.0), (float(now['pairs']), float(now['reports']))])
            order = sorted(capacities)
            for (k, x), (q, y) in zip(order, order[1:]):
                assert -1e-9 <= y - x <= q - k + 1.0e-9

    def band(row, value):
        assert int(row['draws']) == 4096 and int(row['comparisons']) == 126
        width = float(row['critical']) * float(row['se'])
        near(value - width, row['simultaneous_lo'])
        near(value + width, row['simultaneous_hi'])
        assert float(row['lo']) <= float(row['hi'])

    effects = table(folder / 'effects.tsv')
    for item in effects:
        a, b, m = item['method'], item['similarity'], item['metric']
        val = float(data[a, b][m])
        ref = float(data['Komet', b][m])
        near(val, item['observed'])
        near(ref, item['reference_value'])
        near(val - ref, item['difference'])
        band(item, val - ref)
    accounts = table(folder / 'accounting.tsv')
    for row in accounts:
        method, level = row['method'], row['similarity']

        def recovery(model, quota):
            cells = levels if level == 'all' else [level]
            return sum(float(data[model, k]['at_' + quota]) for k in cells)

        all_gain = recovery(method, method) - recovery('Komet', 'Komet')
        net_cross = recovery(method, 'Komet') - recovery('Komet', method)
        value = {
            'total': all_gain,
            'within_order': (all_gain + net_cross) * 0.5,
            'opportunity': (all_gain - net_cross) * 0.5,
        }[row['term']]
        near(value, row['change'])
        band(row, value)
    assert len(effects) == 90 and len(accounts) == 36 and len({r['critical'] for r in effects + accounts}) == 1
    print('Verified 12 subgroup rows, 90 directional changes and 36 decomposition terms.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('upstream', type=Path, help='Path to graphs/paths/public')
    p.add_argument('--study', type=Path, default=Path(__file__).resolve().parent)
    req = p.parse_args()
    run(req.study, req.upstream)
