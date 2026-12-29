"""Select aggregate rows from the F5 development evidence archive without reading records."""

from argparse import ArgumentParser
import csv
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
SOURCES = {
    'score': 'support/guardRepeatA/summary.tsv',
    'effects': 'komet/bankHistorical/effects.tsv',
    'conditional': 'komet/route/public/assignment.tsv',
    'overall': 'komet/route/public/pairs.tsv',
    'null': 'komet/route/random/assignment_null.tsv',
}
DESCRIPTION = (
    'At validation thresholds, B recovers 208 more reports than historical Komet '
    'across 5,340 development pairs. Precision rises by 0.36 percentage points, '
    'with uncertainty spanning zero. Ordering helps at equal call counts for both '
    'legal partitions. Favouring stronger retained receptor support improves '
    'the order of reports relative to sampled non-reports within proteins.'
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select(root, out):
    paths = {name: root / route for name, route in SOURCES.items()}
    tables = {}
    for name, path in paths.items():
        with path.open(encoding='utf8', newline='') as source:
            tables[name] = list(csv.DictReader(source, delimiter='\t'))

    def one(name, **f):
        hits = [r for r in tables[name] if all(r[k] == v for k, v in f.items())]
        assert len(hits) == 1, (name, f, len(hits))
        return hits[0]

    def number(value):
        return str(int(float(value)))

    rows = []

    def add(panel, arm, label, origin, n, metric, record, field='difference', **more):
        row = dict(
            panel=panel,
            arm=arm,
            label=label,
            source=origin,
            n=number(n),
            metric=metric,
            value=record[field],
            low=record.get('low', 'na'),
            high=record.get('high', 'na'),
            recall='na',
            reports='na',
            cutoff='na',
            null_exceedances='na',
            shuffles='na',
        )
        row.update(more)
        rows.append(row)

    series = {'K': 'Komet', 'B': 'B_both_full', 'A': 'A_both_full'}
    score = {arm: one('score', method=method) for arm, method in series.items()}
    for arm, r in score.items():
        assert (r['n'], r['reports'], r['sampled'], r['validation'], r['proteins']) == (
            '5340',
            '2578',
            '2762',
            '2768',
            '436',
        )
        add(
            'A',
            arm,
            series[arm],
            'score',
            r['predicted'],
            'precision',
            r,
            'precision',
            recall=r['recall'],
            reports=number(r['tp']),
            cutoff=r['cutoff'],
        )
    for part in ['ordering', 'volume', 'total']:
        for arm in ('B', 'A'):
            r = one(
                'effects', method=series[arm], reference='Komet', policy='fixed_MCC', metric='precision', component=part
            )
            assert r['draws'] == '4096'
            add('B', arm, part, 'effects', 5340, 'delta_precision', r)
    for part in ['at_right_count', 'at_left_count']:
        for arm in ('B', 'A'):
            r = one(
                'effects', method=series[arm], reference='Komet', policy='fixed_MCC', metric='reports', component=part
            )
            count = score['K' if part == 'at_right_count' else arm]['predicted']
            add('C', arm, part, 'effects', count, 'delta_reports', r)
    for arm, label in [('full', 'Full'), ('half', 'Half'), ('earlier', 'Earlier'), ('eight', 'Eight')]:
        kind = 'overall' if arm == 'eight' else 'conditional'
        method = 'full' if arm == 'eight' else arm
        high, low = ('eight', 'opposite_eight') if arm == 'eight' else ('prefer', 'avoid')
        r = one(kind, method=method + '_' + high, reference=method + '_' + low, metric='protein_macro')
        rand = one('null', approach=method, chosen=high, control=low, randomisation='stratified')
        assert (
            abs(float(rand['difference' if kind == 'conditional' else 'global_difference']) - float(r['difference']))
            < 1e-12
        )
        add(
            'D',
            arm,
            label,
            kind,
            r['mixed_groups'],
            'delta_concordance',
            r,
            null_exceedances=rand['at_least_observed'],
            shuffles=rand['draws'],
        )
    out.mkdir(parents=True, exist_ok=True)
    payload = out / 'plot.tsv'
    with payload.open('w', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t', lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    manifest = dict(
        description=DESCRIPTION,
        sha256=digest(payload),
        rows=len(rows),
        inputs={key: dict(path=SOURCES[key], sha256=digest(path)) for key, path in paths.items()},
    )
    (out / 'sources.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf8', newline='\n')


if __name__ == '__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('f5_receptor', type=Path)
    ap.add_argument('--out', type=Path, default=HERE)
    args = ap.parse_args()
    select(args.f5_receptor, args.out)
