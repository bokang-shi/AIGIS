"""Reproduce paired contrasts across two double-cold development panels, from public aggregate scores only."""

import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

COHORTS = {'bindingdb': (14928, 5640), 'biosnap': (9766, 5001)}
ENDPOINTS = ('auroc', 'within_drug', 'within_protein')
ALL = (*ENDPOINTS, 'ap', 'pairs_drug', 'pairs_protein')
PAIRS = {
    'static_graph': ('rewire', 'static__all__balanced', 'static__swapped__balanced'),
    'relative_graph': ('rewire', 'relative__all__balanced', 'relative__swapped__balanced'),
    'signed_graph': ('fixed', 'aligned__balanced', 'support__balanced'),
    'maximal_sign_change': ('fixed', 'aligned__balanced', 'maximal__balanced'),
    'product_identity': ('exact/product', 'main', 'reassigned'),
    'product_sign': ('exact/product', 'main', 'maximum'),
    'functional_views': ('exact/views', 'seq_functional', 'sequence'),
    'physical_view': ('exact/views', 'seq_physical', 'sequence'),
    'catalogue_given_sequence': ('exact/views', 'full', 'full_strict'),
    'catalogue_alone': ('exact/views', 'catalogue', 'catalogue_strict'),
}
# Same coefficient across panels, using the native scale of the archived score.
PRACTICE = {
    'static_graph': ('rewire', 'static__all__balanced', 'add_static__all__balanced__0.25'),
    'relative_graph': ('rewire', 'relative__all__balanced', 'add_relative__all__balanced__0.25'),
    'occupancy_graph': ('fixed', 'support__balanced', 'add_support__balanced__0.25'),
    'product': ('exact/product', 'main', 'add_main_0.25'),
    'extended_product': ('exact/product', 'extended', 'add_extended_0.25'),
    'functional_product': ('exact/views', 'seq_functional', 'add_seq_functional'),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def near(x, y):
    if not math.isclose(x, y, rel_tol=0, abs_tol=1e-10):
        raise ValueError((x, y))


def index(rows, *keys):
    data = {tuple(r[k] for k in keys): r for r in rows}
    assert len(data) == len(rows) > 0
    return data


class Bank:
    def __init__(self, base, study, tag, sources):
        group = 'exact' if study.startswith('exact/') else ''
        registry = base / group / 'manifest.json'

        def stamp(file):
            rel = file.relative_to(base).as_posix()
            rec = dict(sha256=sha(file), bytes=file.stat().st_size)
            assert sources.setdefault(rel, rec) == rec
            return rec

        stamp(registry)
        records = json.loads(registry.read_text('utf-8'))['files']

        def read(key):
            file = base / study / tag / (key + '.tsv')
            rec = stamp(file)
            signed = records[file.relative_to(registry.parent).as_posix()]
            assert all(signed[k] == v for k, v in rec.items())
            with file.open('r', encoding='utf-8', newline='') as f:
                rows = list(csv.DictReader(f, delimiter='\t'))
            assert len(rows) == signed['rows']
            return rows

        self.summary = index(read('summary'), 'method')
        self.whole = index(read('whole'), 'method')
        self.comparisons = index(read('comparisons'), 'method', 'reference')
        self.seeds = index(read('seeds'), 'method', 'seed')
        self.ids = sorted({sd for _, sd in self.seeds})
        self.support = index(read('support'), 'seed', 'cell', 'axis')
        assert len(self.ids) == 6 and len(self.support) == 192
        for sd in self.ids:
            for axis in ('drug', 't'):
                assert sum(int(self.support[sd, str(i), axis]['rows']) for i in range(16)) == COHORTS[tag][0]
        assert self.whole.keys() == self.summary.keys()
        for (name,), r in self.summary.items():
            assert r['cohort'] == tag and (int(r['n']), int(r['positive'])) == COHORTS[tag]
            for m in ALL:
                value = self.point(name, m)
                assert 0 <= value <= 1
                near(value, statistics.mean(float(self.seeds[name, sd][m]) for sd in self.ids))

    def point(self, name, m, whole=False):
        return float((self.whole if whole else self.summary)[name,][m])

    def compare(self, first, second, m):
        r = self.comparisons[first, second]
        x = self.point(first, m)
        y = self.point(second, m)
        d, lo, hi = [float(r[m + suffix]) for suffix in ('', '_lo', '_hi')]
        near(d, x - y)
        near(d, (lo + hi) / 2)
        assert hi >= lo
        delta = [float(self.seeds[first, sd][m]) - float(self.seeds[second, sd][m]) for sd in self.ids]
        near(d, statistics.mean(delta))
        np = sum(z > 0 for z in delta)
        assert int(r[m + '_positive']) == np
        return dict(
            first=x,
            second=y,
            delta=d,
            lo=lo,
            hi=hi,
            se=(hi - lo) / (2 * 1.96),
            positive_of_six=np,
            whole_delta=self.point(first, m, True) - self.point(second, m, True),
        )

    def equivalent(self, method, other, counterpart):
        assert self.ids == other.ids and self.support == other.support
        for m in ALL:
            for wh in [False, True]:
                near(self.point(method, m, wh), other.point(counterpart, m, wh))
            for sd in self.ids:
                near(float(self.seeds[method, sd][m]), float(other.seeds[counterpart, sd][m]))


def prefixed(name, d):
    return {name + '_' + k: v for k, v in d.items()}


def analyse(root):
    sources = {}
    records = {f: [] for f in ('contrasts', 'pair_weighted', 'scores', 'practical', 'decomposition', 'support')}
    sets = sorted({item[0] for item in (*PAIRS.values(), *PRACTICE.values())})
    groups = {}
    for tag, (n, p) in COHORTS.items():
        data = {s: Bank(root, s, tag, sources) for s in sets}
        groups[tag] = data
        for bank in data.values():
            bank.equivalent('anchor', data['fixed'], 'anchor')
        rw = data['rewire']
        fs = data['fixed']
        rw.equivalent('relative__all__balanced', fs, 'aligned__balanced')
        data['exact/product'].equivalent('main', data['exact/views'], 'full')
        for axis in ('drug', 't'):
            s = [v for (_, _, a), v in fs.support.items() if a == axis]
            records['support'].append(
                dict(
                    panel=tag,
                    n=n,
                    positive=p,
                    axis='protein' if axis == 't' else axis,
                    rectangles=len(s),
                    mixed_appearances=sum(int(v['mixed']) for v in s),
                    pair_appearances=sum(int(v['pairs']) for v in s),
                    min_mixed=min(int(v['mixed']) for v in s),
                    max_mixed=max(int(v['mixed']) for v in s),
                )
            )
        names = {(s, 'anchor') for s in sets} | {
            (s, name) for s, a, b in (*PAIRS.values(), *PRACTICE.values()) for name in (a, b)
        }
        for study, method in sorted(names):
            bank = data[study]
            records['scores'].append(
                dict(
                    panel=tag,
                    n=n,
                    positive=p,
                    study=study,
                    method=method,
                    **{m: bank.point(method, m) for m in ALL},
                    **{'whole_' + m: bank.point(method, m, True) for m in ALL},
                )
            )
        for m in ENDPOINTS:
            a = rw.compare(*PAIRS['relative_graph'][1:], m)
            b = fs.compare(*PAIRS['signed_graph'][1:], m)
            gap = b['second'] - a['second']
            near(gap, a['delta'] - b['delta'])
            records['decomposition'].append(
                dict(
                    panel=tag,
                    metric=m,
                    aligned=a['first'],
                    occupancy=b['second'],
                    exchange=a['second'],
                    aligned_minus_exchange=a['delta'],
                    aligned_minus_occupancy=b['delta'],
                    occupancy_minus_exchange=gap,
                )
            )
        for label, (study, a, b) in PRACTICE.items():
            bank = data[study]
            for m in (*ENDPOINTS, 'ap'):
                solo = bank.compare(a, 'anchor', m)
                mix = bank.compare(b, 'anchor', m)
                records['practical'].append(
                    dict(
                        panel=tag,
                        experiment=label,
                        study=study,
                        score=a,
                        combined=b,
                        metric=m,
                        anchor=solo['second'],
                        **prefixed('solo', solo),
                        **prefixed('mix', mix),
                    )
                )
    family = len(PAIRS) * len(ENDPOINTS)
    sensitivity = ('pairs_drug', 'pairs_protein')
    all_size = family + len(PAIRS) * len(sensitivity)
    for label, (study, a, b) in PAIRS.items():
        for m in (*ENDPOINTS, *sensitivity):
            binding, bio = (groups[tag][study].compare(a, b, m) for tag in COHORTS)
            d = bio['delta'] - binding['delta']
            rec = dict(
                experiment=label,
                metric=m,
                study=study,
                first=a,
                second=b,
                **prefixed('bindingdb', binding),
                **prefixed('biosnap', bio),
                gap=d,
                whole_gap=bio['whole_delta'] - binding['whole_delta'],
            )
            bounds = [(1, 'one'), (all_size, 'expanded')]
            if m in ENDPOINTS:
                bounds.append((family, 'family'))
            for count, key in bounds:
                # Bonferroni over both marginal effects used to construct each of count gaps.
                z = statistics.NormalDist().inv_cdf(1 - 0.05 / (4 * count))
                half = z * (bio['se'] + binding['se'])
                rec[key + '_lo'] = d - half
                rec[key + '_hi'] = d + half
            if m in sensitivity:
                records['pair_weighted'].append(rec)
            else:
                records['contrasts'].append(rec)
    assert len(records['contrasts']) == family == 30 and len(records['pair_weighted']) == 20 and all_size == 50
    # Rearrange the same four terms in the simultaneous region.
    # There is no extra independence assumption and the equality is descriptive.
    by = {(r['experiment'], r['metric']): r for r in records['contrasts']}
    bounds = []
    for m in ENDPOINTS:
        u = by['relative_graph', m]
        v = by['signed_graph', m]
        gap = u['gap'] - v['gap']
        values = {r['panel']: r['occupancy_minus_exchange'] for r in records['decomposition'] if r['metric'] == m}
        near(gap, values['biosnap'] - values['bindingdb'])
        bounds.append(
            dict(
                metric=m,
                **values,
                gap=gap,
                family_lo=u['family_lo'] - v['family_hi'],
                family_hi=u['family_hi'] - v['family_lo'],
                expanded_lo=u['expanded_lo'] - v['expanded_hi'],
                expanded_hi=u['expanded_hi'] - v['expanded_lo'],
            )
        )
    records['occupancy_gap'] = bounds
    return sources, records


def run(root, dst):
    if not __debug__:
        raise RuntimeError('Run without Python optimisation')
    sources, tables = analyse(root)
    dst.mkdir(exist_ok=True, parents=True)

    def save(file, value):
        file.write_bytes((json.dumps(value, sort_keys=True, indent=2) + '\n').encode())

    files = {}
    for name, rows in tables.items():
        path = dst / (name + '.tsv')
        with path.open('w', encoding='utf-8', newline='') as f:
            out = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t', lineterminator='\n')
            out.writeheader()
            for row in rows:
                assert row.keys() == rows[0].keys()
                out.writerow({k: format(v, '.12f') if isinstance(v, float) else v for k, v in row.items()})
        files[path.name] = dict(rows=len(rows), sha256=sha(path))
    save(dst / 'sources.json', sources)
    here = Path(__file__).parent
    for file in (dst / 'sources.json', here / 'cross_panel22.py', here / 'README.md'):
        files[file.name] = dict(sha256=sha(file))
    save(dst / 'manifest.json', dict(development_only=True, retrospective=True, files=files))
    print(sha(dst / 'manifest.json'), len(sources), 'inputs', sum(len(x) for x in tables.values()), 'rows')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path, help='Path to the enclosing km_graph evidence directory')
    p.add_argument('--out', type=Path, required=True)
    arg = p.parse_args()
    run(arg.root, arg.out)
