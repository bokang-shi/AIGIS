"""Check the F5 chart against reported counts and independently reconstruct its confidence bands."""

from pathlib import Path
import json, csv, argparse, hashlib, math


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def rows(path):
    with path.open(newline='', encoding='utf8') as fp:
        return list(csv.DictReader(fp, delimiter='\t'))


def near(a, b):
    assert math.isclose(float(a), float(b), abs_tol=1e-10, rel_tol=1e-11), (a, b)


def audit(evidence, figure):
    sources = json.loads((figure / 'sources.json').read_bytes())
    assert sha(evidence / 'manifest.json') == sources['source_manifest']
    assert sha(figure / 'plot.tsv') == sources['sha256']
    panel = rows(figure / 'plot.tsv')
    assert len(panel) == 20
    for k, v in sources['files'].items():
        assert sha(evidence / k) == v
    chart = {(p['panel'], int(p['order'])): p for p in panel}
    assert len(chart) == 20
    raw = {x: {r['method']: r for r in rows(evidence / x / 'public/summary.tsv')} for x in ('paths', 'swap', 'cold')}
    ordinary = rows(evidence / 'paths/intervals/crossed.tsv')
    table = {
        k: rows(evidence / x / 'simultaneous.tsv')
        for k, x in [('B', 'paths/selection'), ('C', 'swap/intervals'), ('D', 'cold/intervals')]
    }
    for key, d in raw['paths'].items():
        assert int(d['records']) == 5340 and int(d['reports']) == 2578
        assert int(d['calls']) == int(d['tp']) + int(d['fp'])
        near(d['precision'], int(d['tp']) / int(d['calls']))
        near(d['recall'], int(d['tp']) / 2578)
    bands = 0
    for (k, i), row in chart.items():
        left, right, metric = row['method'], row['reference'], row['metric']
        factor = 1 if k == 'B' else 100
        assert int(row['scale']) == factor
        source = raw[dict(A='paths', B='paths', C='swap', D='cold')[k]]
        left_value, right_value = float(source[left][metric]), float(source[right][metric])
        delta = left_value - right_value
        near(row['observed'], factor * left_value)
        near(row['baseline'], factor * right_value)
        near(row['effect'], factor * delta)
        if k in ('A', 'B'):
            assert left == ('graph_walk', 'dual_walk')[i % 2] and right == 'Komet'
            if k == 'A':
                assert metric == ('precision', 'recall')[i // 2] and row['sensitivity'] == 'threshold_refit'
                tests = [('fixed_MCC', metric, ''), ('reestimated_MCC', metric, 'outer_')]
            else:
                n = (1629, 1842, 2338)[i // 2]
                assert metric == f'reports_{n}' and row['label'] == f'{n:,}'
                for name, value in ((left, left_value), (right, right_value)):
                    near(float(source[name][f'precision_{n}']) * n, value)
                    near(float(source[name][f'recall_{n}']) * 2578, value)
                tests = [('fixed_' + str(n), 'reports', '')]
            for case, axis, prefix in tests:
                (r,) = [
                    z
                    for z in ordinary
                    if (z['method'], z['reference'], z['policy'], z['metric']) == (left, right, case, axis)
                ]
                assert int(r['draws']) == 4096
                near(r['difference'], delta)
                for end in ('low', 'high'):
                    near(row[prefix + end], factor * float(r[end]))
                bands += 1
        if k == 'C':
            assert left == ('graph_one', 'graph', 'walk', 'graph_walk', 'dual_walk')[i]
            assert right == 'swapmean_' + left and metric == 'auc'
        if k == 'D':
            assert left == 'cold_joint' and metric == 'auc'
            assert right == ('warm_joint', 'cold_rewired', 'cold_marginal', 'cold_reports', 'cold_sampled')[i]
        if k in ('C', 'D') or (k == 'B' and i < 2):
            (r,) = [z for z in table[k] if (z['method'], z['reference'], z['metric']) == (left, right, metric)]
            assert int(r['comparisons']) == {'B': 73, 'C': 23, 'D': 37}[k] and int(r['draws']) == 4096
            width = float(r['critical']) * float(r['spread'])
            near(r['difference'], delta)
            prefix = 'outer_' if k == 'B' else ''
            near(row[prefix + 'low'], factor * (delta - width))
            near(row[prefix + 'high'], factor * (delta + width))
            bands += 1
    assert bands == 26
    print('Verified 20 effects and 26 intervals in four panels against seven public aggregate tables.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--figure', type=Path, default=Path(__file__).resolve().parent)
    opt = p.parse_args()
    audit(opt.root, opt.figure)
