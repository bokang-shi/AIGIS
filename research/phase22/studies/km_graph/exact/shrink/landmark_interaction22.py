"""Two-factor summary for exact product forecasts. Uses paired aggregate contrasts only."""

from pathlib import Path
import csv, io, statistics
import correction_scope22 as c


def delta(table, metric, k1, k0):
    row = table[k1, k0]
    d = float(row[metric])
    lo, hi = [float(row[metric + suffix]) for suffix in ('_lo', '_hi')]
    c.close(d, (lo + hi) * 0.5)
    assert lo <= d <= hi
    return d, lo, hi, (hi - lo) / 3.92


def writeout(root):
    rows = []
    size = len(c.COHORTS) * len(c.METRICS)
    for panel in c.COHORTS:
        base = root / panel
        values = {v['method']: v for v in c.load(base / 'summary.tsv')}
        pairs = {(v['method'], v['reference']): v for v in c.load(base / 'comparisons.tsv')}
        fixed = 'catalogue'
        earlier = 'catalogue_conditional'
        sampled = 'cycle_original'
        crossed = 'cycle_rotated'
        for m in c.METRICS:
            old = delta(pairs, m, earlier, fixed)
            matched = delta(pairs, m, crossed, sampled)
            raw_draw = delta(pairs, m, sampled, fixed)
            rot_draw = delta(pairs, m, crossed, earlier)
            gap = matched[0] - old[0]
            c.close(gap, rot_draw[0] - raw_draw[0])
            direct = [float(values[key][m]) for key in (fixed, earlier, sampled, crossed)]
            c.close(gap, direct[0] + direct[3] - direct[1] - direct[2])
            rec = dict(
                panel=panel,
                metric=m,
                original_fixed=direct[0],
                rotated_fixed=direct[1],
                original_draws=direct[2],
                rotated_draws=direct[3],
            )
            for name, numbers in [
                ('rotation_at_fixed', old),
                ('rotation_at_draws', matched),
                ('draws_at_original', raw_draw),
                ('draws_at_rotation', rot_draw),
            ]:
                rec.update(dict(zip([name + suffix for suffix in ('', '_lo', '_hi', '_se')], numbers, strict=True)))
            rec['interaction'] = gap
            for n, key in [(1, 'one'), (size, 'family')]:
                z = statistics.NormalDist().inv_cdf(1 - 0.05 / (4 * n))
                radius = z * (old[3] + matched[3])
                rec[key + '_lo'] = gap - radius
                rec[key + '_hi'] = gap + radius
            rows.append(rec)
    assert len(rows) == size == 12
    target = io.StringIO()
    writer = csv.DictWriter(target, fieldnames=list(rows[0]), delimiter='\t', lineterminator='\n')
    writer.writeheader()
    for row in rows:
        writer.writerow({k: format(v, '.12f') if isinstance(v, float) else v for k, v in row.items()})
    return target.getvalue().encode('utf8')


if __name__ == '__main__':
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('evidence', type=Path)
    p.add_argument('--out', type=Path)
    args = p.parse_args()
    assert __debug__
    raw = writeout(args.evidence)
    if args.out:
        with args.out.open('xb') as fp:
            fp.write(raw)
    else:
        assert (args.evidence / 'landmarks.tsv').read_bytes() == raw
    print('Verified 12 changes in the effect of the receptor intervention.')
