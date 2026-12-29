"""Inspect support, response assignment and repeated contrasts in the released aggregate tables."""

from pathlib import Path
import csv, io, statistics

RAW = (
    ('mix_response', 'mix_history'),
    ('mix_ordinal', 'mix_history'),
    ('mix_response', 'mix_shuffle'),
)
TASKS = ('bindingdb', 'biosnap')
METRICS = ('auroc', 'ap', 'within_drug', 'pairs_drug', 'within_protein', 'pairs_protein')
SCOPES = (('rectangle', 'summary', 'comparisons'), ('whole', 'whole', 'whole_contrasts'))


def read(root, key):
    with (root / (key + '.tsv')).open(encoding='utf8', newline='') as fp:
        return list(csv.DictReader(fp, delimiter='\t'))


def diagnostic(root):
    """Derive descriptive intervals for three contrasts with one deliberately wide multiplier.

    The multiplier covers all entries in the four comparison tables including
    correlated and reciprocal contrasts. It does not cover prior model selection.
    """
    records = []
    count = 0
    for tag in TASKS:
        for unit, summary, matched in SCOPES:
            p = root / tag
            rows = read(p, matched)
            points = {x['method']: x for x in read(p, summary)}
            paired = {(x['method'], x['reference']): x for x in rows}
            assert len(paired) == len(rows) == 648 and len(points) == 82
            count += len(paired) * len(METRICS)
            for method, control in RAW:
                r = paired[method, control]
                for m in METRICS:
                    a = float(points[method][m])
                    b = float(points[control][m])
                    x, lo, hi = (float(r[m + k]) for k in ('', '_lo', '_hi'))
                    assert abs(x - a + b) < 1e-11 and lo < x < hi and abs(lo + hi - 2 * x) < 1e-11
                    # score20.effect, score20.evaluate and pooled22.compare all use 1.96.
                    se = (hi - lo) / 3.92
                    records.append(
                        dict(
                            panel=tag,
                            pooling=unit,
                            method=method,
                            control=control,
                            metric=m,
                            score=a,
                            control_score=b,
                            delta=x,
                            paired_se=se,
                            nominal_low=lo,
                            nominal_high=hi,
                        )
                    )
    assert count == 15552 and len(records) == 72
    z = statistics.NormalDist().inv_cdf(1 - 0.05 / (2 * count))
    for r in records:
        width = z * r['paired_se']
        r.update(comparisons=count, critical=z, wide_low=r['delta'] - width, wide_high=r['delta'] + width)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, list(records[0]), delimiter='\t', lineterminator='\n')
    writer.writeheader()
    for r in records:
        writer.writerow({k: format(v, '.12f') if isinstance(v, float) else v for k, v in r.items()})
    return buf.getvalue().encode('utf8')


if __name__ == '__main__':
    import sys

    target = Path(sys.argv[1])
    assert diagnostic(target) == (target / 'mechanism.tsv').read_bytes()
    print('Verified 72 raw effects under the reported 15,552-comparison sensitivity.')
