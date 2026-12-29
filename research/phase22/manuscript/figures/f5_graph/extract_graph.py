"""Extract the F5 evidence shown in the figure from issued aggregate files only."""

from pathlib import Path
import csv, json, argparse, hashlib


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build(root, out):
    out.mkdir(parents=True, exist_ok=True)
    spec = json.loads((root / 'manifest.json').read_bytes())
    files = {}

    def load(key):
        name = key + '.tsv'
        info = spec['files'][name]
        assert digest(root / name) == info['sha256']
        with (root / name).open(encoding='utf8', newline='') as fp:
            rows = list(csv.DictReader(fp, delimiter='\t'))
        assert len(rows) == info['rows']
        files[name] = info['sha256']
        return rows

    def one(rows, **where):
        (hit,) = [row for row in rows if all(row[k] == v for k, v in where.items())]
        return hit

    summaries = {k: {row['method']: row for row in load(k + '/public/summary')} for k in ('paths', 'swap', 'cold')}
    ordinary = load('paths/intervals/crossed')
    sensitivity = load('paths/selection/simultaneous')
    assignments = load('swap/intervals/simultaneous')
    omitted = load('cold/intervals/simultaneous')
    evidence = []

    def add(panel, order, label, d, r, metric, unit, change, policy, check=None, extra='none'):
        first, second = float(d[metric]), float(r[metric])
        diff = first - second
        assert abs(diff - float(change['difference'])) < 1e-9
        if check is not None:
            assert abs(diff - float(check['difference'])) < 1e-9
        evidence.append(
            dict(
                panel=panel,
                order=order,
                label=label,
                method=d['method'],
                reference=r['method'],
                metric=metric,
                scale=unit,
                observed=first * unit,
                baseline=second * unit,
                effect=diff * unit,
                low=float(change['low']) * unit,
                high=float(change['high']) * unit,
                interval=policy,
                sensitivity=extra,
                outer_low=float(check['low']) * unit if check is not None else 'NA',
                outer_high=float(check['high']) * unit if check is not None else 'NA',
            )
        )

    for idx, method in enumerate(('graph_walk', 'dual_walk')):
        d = summaries['paths'][method]
        z = summaries['paths']['Komet']
        pick = dict(method=method, reference='Komet')
        for group, k in enumerate(('precision', 'recall')):
            x = one(ordinary, policy='fixed_MCC', metric=k, **pick)
            extra = one(ordinary, policy='reestimated_MCC', metric=k, **pick)
            add('A', group * 2 + idx, k.title(), d, z, k, 100, x, 'paired', extra, 'threshold_refit')
        for group, k in enumerate(('1629', '1842', '2338')):
            x = one(ordinary, policy='fixed_' + k, metric='reports', **pick)
            extra = one(sensitivity, metric='reports_1629', **pick) if group == 0 else None
            add(
                'B',
                group * 2 + idx,
                f'{int(k):,}',
                d,
                z,
                'reports_' + k,
                1,
                x,
                'paired',
                extra,
                'simultaneous_73' if group == 0 else 'none',
            )
    for idx, (k, label) in enumerate(
        [
            ('graph_one', 'Direct links'),
            ('graph', 'Two scopes'),
            ('walk', 'Walks alone'),
            ('graph_walk', 'Long walks'),
            ('dual_walk', 'With reciprocal'),
        ]
    ):
        comparison = 'swapmean_' + k
        x = one(assignments, method=k, reference=comparison, metric='auc')
        add('C', idx, label, summaries['swap'][k], summaries['swap'][comparison], 'auc', 100, x, 'simultaneous_23')
    for idx, (k, label) in enumerate(
        [
            ('warm_joint', 'Warm control'),
            ('cold_rewired', 'Rewired'),
            ('cold_marginal', 'Marginals'),
            ('cold_reports', 'Reports only'),
            ('cold_sampled', 'Sampled only'),
        ]
    ):
        x = one(omitted, method='cold_joint', reference=k, metric='auc')
        add('D', idx, label, summaries['cold']['cold_joint'], summaries['cold'][k], 'auc', 100, x, 'simultaneous_37')
    points = out / 'plot.tsv'
    with points.open('w', encoding='utf8', newline='') as fp:
        w = csv.DictWriter(fp, list(evidence[0]), delimiter='\t', lineterminator='\n')
        w.writeheader()
        w.writerows(sorted(evidence, key=lambda p: (p['panel'], p['order'])))
    result = dict(
        development_only=True,
        files=files,
        source_manifest=digest(root / 'manifest.json'),
        rows=len(evidence),
        sha256=digest(points),
        held=spec['held'],
        reports=spec['positive'],
    )
    (out / 'sources.json').write_text(
        json.dumps(result, indent=2, sort_keys=True) + '\n', encoding='utf8', newline='\n'
    )
    print('Extracted', len(evidence), 'effects from', len(files), 'tables', digest(points))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root', type=Path)
    ap.add_argument('--out', type=Path, required=True)
    opt = ap.parse_args()
    build(opt.root, opt.out)
