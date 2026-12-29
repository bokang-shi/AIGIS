"""Extract the F5 workload figure from aggregate-only evidence."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
USED = (
    'exposure/curves.tsv',
    'exposure/paired.tsv',
    'exposure/subsets.tsv',
    'public/summary.tsv',
    'intervals/crossed.tsv',
)
ACTORS = ('Komet', 'support', 'tail')
AMOUNTS = (1629, 1842, 2338)
TITLE = 'A fixed opportunity comparison on the held-protein BioSNAP panel'
DESCRIPTION = (
    'The primary reciprocal AIGIS score returns more reports than Komet at the same workload. '
    'The paired increase is 40, 69 and 150 at 1,629, 1,842 and 2,338 calls. '
    'Among 99 cold pairs the global quota sends fewer calls there. '
    'The original MCC cutoffs and a restricted quota give a different picture.'
)


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def extract(root):
    manifest = json.loads((root / 'manifest.json').read_bytes())['files']
    tables = {}
    provenance = {}
    for name in USED:
        path = root / name
        pin = digest(path)
        with path.open('r', encoding='utf8', newline='') as stream:
            rows = list(csv.DictReader(stream, delimiter='\t'))
        assert pin == manifest[name]['sha256'] and len(rows) == manifest[name]['rows']
        tables[name] = rows
        provenance[name] = pin

    def row(path, **keys):
        matches = [r for r in tables[path] if all(r[k] == str(v) for k, v in keys.items())]
        assert len(matches) == 1, (path, keys)
        return matches[0]

    def comparison(x, method):
        effect = row(USED[1], budget=x, method=method, reference='Komet', metric='reports')
        values = {k: float(effect[k]) for k in ('difference', 'low', 'high')}
        if x in AMOUNTS:
            check = row(USED[4], method=method, reference='Komet', policy='fixed_' + str(x), metric='reports')
            for k, v in values.items():
                assert abs(float(check[k]) - v) < 1e-8
        return values

    costs = sorted({int(r['budget']) for r in tables[USED[0]]})
    assert len(costs) == 23
    curve = []
    for x in costs:
        precision = {}
        for actor in ACTORS:
            item = row(USED[0], budget=x, method=actor)
            precision[actor] = float(item['precision'])
            assert abs(precision[actor] * x - float(item['recovered'])) < 1e-8
        effect = comparison(x, 'support')
        assert abs(effect['difference'] - (precision['support'] - precision['Komet']) * x) < 1e-8
        curve.append(dict(n=x, precision=precision, **effect))

    cold = {}
    decided = {}
    for actor in ACTORS:
        full = row(USED[3], method=actor)
        decided[actor] = dict(n=int(full['calls']), hits=int(full['tp']), precision=float(full['precision']))
        entry = row(USED[2], method=actor, subgroup='connectivity_in_neither')
        assert int(entry['n']) == 99 and int(entry['positive']) == 60
        assert int(entry['proteins']) == 66 and int(entry['molecules']) == 55
        groups = {}
        for policy, total, correct in (
            ('overall', 'global_calls_1629', 'global_reports_1629'),
            ('local', 'local_calls_1629', 'local_reports_1629'),
            ('threshold', 'calls', 'reports'),
        ):
            n = int(float(entry[total]))
            h = int(float(entry[correct]))
            assert float(entry[total]) == n and float(entry[correct]) == h and h <= n
            groups[policy] = dict(n=n, h=h)
        cold[actor] = groups
    fixed = [dict(n=x, method=actor, **comparison(x, actor)) for x in AMOUNTS for actor in ACTORS[1:]]
    return dict(
        title=TITLE, description=DESCRIPTION, sources=provenance, observed=decided, curves=curve, fixed=fixed, cold=cold
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evidence_directory', type=Path)
    parser.add_argument('--out', type=Path, default=HERE)
    cfg = parser.parse_args()
    data = extract(cfg.evidence_directory)
    cfg.out.mkdir(exist_ok=True, parents=True)
    target = cfg.out / 'workload.json'
    target.write_text(json.dumps(data, sort_keys=True, indent=2) + '\n', encoding='utf8', newline='\n')
    print(digest(target))
