"""Derive partner-offset sensitivities solely from the signed ordinal-vote aggregates."""

from pathlib import Path
import csv, statistics, json, argparse, hashlib, io

TAGS = ('bindingdb', 'biosnap')
METRICS = ('auroc', 'ap', 'within_drug', 'pairs_drug', 'within_protein', 'pairs_protein')
TERMS = ('rank_near', 'rank', 'support_near', 'support')
COMPARISONS = (('rank_near', 'support'), ('support_near', 'support'), ('rank', 'support'), ('rank_near', 'rank'))
FAMILY = len(COMPARISONS) * len(TAGS) * len(METRICS)
Z = statistics.NormalDist().inv_cdf(1.0 - 0.05 / (2 * FAMILY))


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load(path):
    with path.open(encoding='utf8', newline='') as fp:
        return list(csv.DictReader(fp, delimiter='\t'))


def close(x, y):
    assert abs(float(x) - float(y)) < 1.0e-11


def tsv(rows):
    fp = io.StringIO()
    writer = csv.DictWriter(fp, fieldnames=list(rows[0]), delimiter='\t', lineterminator='\n')
    writer.writeheader()
    for r in rows:
        writer.writerow({k: format(v, '.12f') if isinstance(v, float) else v for k, v in r.items()})
    return fp.getvalue().encode('utf8')


def inputs(source):
    path = source / 'manifest.json'
    digest = sha(path)
    assert digest == 'b5101ba63c3ce566ed8578da6e7bc73339b562a079f50eb2e65ea2c974fc90a0'
    files = json.loads(path.read_bytes())['files']
    for tag in TAGS:
        for key in ('summary', 'comparisons', 'seeds', 'whole', 'support'):
            label = f'{tag}/{key}.tsv'
            assert sha(source / label) == files[label]['sha256']
    return digest


def derive(source):
    assert __debug__
    inputs(source)
    summary = []
    changes = []
    margins = []
    for tag in TAGS:
        root = source / tag
        scores = {r['method']: r for r in load(root / 'summary.tsv')}
        whole = {r['method']: r for r in load(root / 'whole.tsv')}
        seeds = {(r['method'], r['seed']): r for r in load(root / 'seeds.tsv')}
        paired = {(r['method'], r['reference']): r for r in load(root / 'comparisons.tsv')}
        allocations = sorted({q for _, q in seeds})
        assert len(allocations) == 6
        support = load(root / 'support.tsv')
        for m in METRICS:

            def get(row):
                return float(row[m])

            def data(key):
                return [get(seeds[key, sd]) for sd in allocations]

            def contrast(a, b):
                return [x - y for x, y in zip(data(a), data(b), strict=True)]

            def whole_delta(a, b):
                return get(whole[a]) - get(whole[b])

            values = {k: get(scores[k]) for k in TERMS}
            intervals = []
            for a, b in COMPARISONS:
                row = paired[a, b]
                estimate, lo, hi = [float(row[m + s]) for s in ('', '_lo', '_hi')]
                width = (hi - lo) / (2 * 1.96)
                change = contrast(a, b)
                close(estimate, values[a] - values[b])
                close(estimate, statistics.mean(change))
                close(estimate, (lo + hi) / 2.0)
                assert int(row[m + '_positive']) == sum(q > 0 for q in change)
                intervals.append(width)
                margins.append(
                    dict(
                        panel=tag,
                        metric=m,
                        method=a,
                        reference=b,
                        delta=estimate,
                        nominal_lo=lo,
                        nominal_hi=hi,
                        simultaneous_lo=estimate - Z * width,
                        simultaneous_hi=estimate + Z * width,
                        positive=sum(q > 0 for q in change),
                    )
                )
            axis = 'drug' if m.endswith('_drug') else 't' if m.endswith('_protein') else ''
            units = [row for row in support if row['axis'] == axis]
            summary.append(
                dict(
                    panel=tag,
                    metric=m,
                    pairs=int(scores['rank']['n']),
                    positive=int(scores['rank']['positive']),
                    mixed_appearances=sum(int(row['mixed']) for row in units) if units else 'na',
                    comparable_appearances=sum(int(row['pairs']) for row in units) if units else 'na',
                    **values,
                    rank_shift=values['rank'] - values['rank_near'],
                    support_shift=values['support'] - values['support_near'],
                )
            )
            before = contrast('rank_near', 'support_near')
            after = contrast('rank', 'support')
            shrunk = [x - y for x, y in zip(before, after, strict=True)]
            primary = whole_delta('rank_near', 'support_near')
            centred = whole_delta('rank', 'support')
            for key, v, width, pooled in (
                ('unadjusted', before, intervals[0] + intervals[1], primary),
                ('centred', after, intervals[2], centred),
                ('removed', shrunk, intervals[3] + intervals[1], primary - centred),
            ):
                est = statistics.mean(v)
                changes.append(
                    dict(
                        panel=tag,
                        metric=m,
                        contrast=key,
                        delta=est,
                        simultaneous_lo=est - Z * width,
                        simultaneous_hi=est + Z * width,
                        positive=sum(x > 0 for x in v),
                        minimum=min(v),
                        maximum=max(v),
                        without_best=statistics.mean(sorted(v)[:-1]),
                        mean_forecasts=pooled,
                    )
                )
            close(
                statistics.mean(shrunk),
                values['rank_near'] - values['rank'] - values['support_near'] + values['support'],
            )
    assert len(margins) == FAMILY == 48
    return {'points.tsv': tsv(summary), 'sensitivity.tsv': tsv(changes), 'component_intervals.tsv': tsv(margins)}


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', type=Path, default=Path(__file__).resolve().parent.parent / 'votes')
    ap.add_argument('--write', type=Path, help='Optional new folder for regenerated aggregate tables')
    args = ap.parse_args()
    data = derive(args.source)
    if args.write:
        args.write.mkdir(parents=True, exist_ok=False)
        for name, text in data.items():
            (args.write / name).write_bytes(text)
    else:
        here = Path(__file__).resolve().parent
        card = json.loads((here / 'manifest.json').read_bytes())
        assert inputs(args.source) == card['source'] and card['components'] == FAMILY
        for name, receipt in card['files'].items():
            path = here / name
            assert sha(path) == receipt['sha256'] and path.stat().st_size == receipt['bytes']
        assert all((here / name).read_bytes() == text for name, text in data.items())
        print('Verified 48 component intervals, 12 score lines and 36 gap comparisons.')
