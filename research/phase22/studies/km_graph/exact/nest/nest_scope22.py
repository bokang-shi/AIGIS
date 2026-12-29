"""Recover anchor deltas and a broad multiplicity sensitivity from two aggregate double-cold studies."""

from pathlib import Path
import argparse
import csv
import hashlib
import io
import statistics

COHORTS = {'bindingdb': (14928, 5640), 'biosnap': (9766, 5001)}
METRICS = ('auroc', 'ap', 'within_drug', 'pairs_drug', 'within_protein', 'pairs_protein')
PRIMARY = 'add_mix_lift'
MODELS = 42  # 39 nested corrections and three historical controls
FAMILY = MODELS * len(COHORTS) * len(METRICS)


def load(path):
    with path.open(encoding='utf-8', newline='') as fp:
        return list(csv.DictReader(fp, delimiter='\t'))


def close(x, y):
    if not abs(x - y) < 1e-10:
        raise ValueError((x, y))


def report(folder):
    assert __debug__
    table = []
    first = None
    for tag, (n, p) in COHORTS.items():
        base = folder / tag
        rows = {r['method']: r for r in load(base / 'summary.tsv')}
        methods = sorted(k for k in rows if k.startswith(('add_', 'unit_')))
        assert len(methods) == MODELS and PRIMARY in methods and (first is None or methods == first)
        first = methods
        assert all(int(r['n']) == n and int(r['positive']) == p for r in rows.values())
        primary = [x for x in load(base / 'comparisons.tsv') if x['reference'] == 'anchor' and x['method'] in methods]
        pooled = {x['method']: x for x in load(base / 'whole_contrasts.tsv') if x['reference'] == 'anchor'}
        assert len(primary) == MODELS and sorted(x['method'] for x in primary) == methods
        seeds = {(x['method'], x['seed']): x for x in load(base / 'seeds.tsv')}
        alloc = sorted({s for _, s in seeds})
        assert len(alloc) == 6
        for rec in sorted(primary, key=lambda r: r['method']):
            name = rec['method']
            for m in METRICS:
                old, new = float(rows['anchor'][m]), float(rows[name][m])
                delta, lo, hi = (float(rec[m + suffix]) for suffix in ('', '_lo', '_hi'))
                close(new - old, delta)
                close((lo + hi) * 0.5, delta)
                assert lo <= delta <= hi
                diff = [float(seeds[name, sd][m]) - float(seeds['anchor', sd][m]) for sd in alloc]
                close(statistics.mean(diff), delta)
                assert int(rec[m + '_positive']) == sum(v > 0 for v in diff)
                se = (hi - lo) / (2 * 1.96)
                radius = statistics.NormalDist().inv_cdf(1 - 0.05 / (2 * FAMILY)) * se
                table.append(
                    dict(
                        panel=tag,
                        n=n,
                        positive=p,
                        method=name,
                        prior_control=int(name in ('add_rank', 'add_protein_support', 'add_increment_projected')),
                        principal_use=int(tag == 'bindingdb' and name == PRIMARY and m in ('auroc', 'within_protein')),
                        metric=m,
                        anchor=old,
                        score=new,
                        delta=delta,
                        nominal_lo=lo,
                        nominal_hi=hi,
                        comparisons=FAMILY,
                        family_lo=delta - radius,
                        family_hi=delta + radius,
                        positive_of_six=sum(v > 0 for v in diff),
                        allocation_min=min(diff),
                        allocation_max=max(diff),
                        without_best=sum(sorted(diff)[:-1]) / 5,
                        whole_delta=float(pooled[name][m]),
                    )
                )
    assert len(table) == FAMILY == 504 and sum(row['principal_use'] for row in table) == 2
    buff = io.StringIO()
    writer = csv.DictWriter(buff, fieldnames=list(table[0]), delimiter='\t', lineterminator='\n')
    writer.writeheader()
    for row in table:
        writer.writerow({k: format(v, '.12f') if isinstance(v, float) else v for k, v in row.items()})
    return buff.getvalue().encode('utf-8')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('evidence', type=Path, help='The newly restored nested transport evidence folder')
    ap.add_argument('--out', type=Path, help='Optional fresh file path. Otherwise check the shipped table.')
    args = ap.parse_args()
    content = report(args.evidence)
    if args.out:
        with args.out.open('xb') as fp:
            fp.write(content)
    else:
        assert content == (args.evidence / 'corrections.tsv').read_bytes()
    print(hashlib.sha256(content).hexdigest(), FAMILY, 'paired changes')
