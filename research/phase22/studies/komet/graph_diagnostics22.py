"""Role-level and pooled support diagnostics for the graph interventions."""

from collections import defaultdict
import argparse
import numpy as np
import graph_inspect22 as G

L, c = G.L, G.c


def aggregate(rows, by, sums):
    groups = defaultdict(list)
    for item in rows:
        groups[tuple(item[k] for k in by)].append(item)
    result = []
    for keys, hits in sorted(groups.items()):
        row = dict(zip(by, keys, strict=True))
        row['references'] = len(hits)
        for name in sums:
            row[name] = sum(h[name] for h in hits)
        result.append(row)
    return result


def cold(records):
    p = L.packet()
    support = []
    movements = []
    trial_counts = np.zeros(L.N, 'i4')

    def cols(**row):
        return {k: v for k, v in row.items() if isinstance(v, int)}

    for role, book in zip(L.r.ROLES, records, strict=True):
        strict, control, q, meta = L.r.select(p, role)
        assert meta == book['plan']
        slots = q[q >= L.T + L.V]
        seen = np.isin(p['g'][slots], p['g'][control])
        assert not np.isin(p['g'][slots], p['g'][strict]).any() and seen.sum() == meta['warm_known_assessment']
        trial_counts[slots - L.T - L.V] += seen
        support.append(cols(**book['plan']))
        movements.extend(book['checks'])
    assert np.all((trial_counts >= 0) & (trial_counts <= 32))
    cohort = []
    represented = np.isin(p['g'][-L.N :], p['g'][: L.T])
    for status in (False, True):
        for lo, hi in ((0, 0), (1, 8), (9, 16), (17, 24), (25, 31), (32, 32)):
            sample = (trial_counts >= lo) & (trial_counts <= hi) & (represented == status)
            cohort.append(
                dict(
                    in_full_training=int(status),
                    minimum_known=lo,
                    maximum_known=hi,
                    receiving_appearances=32,
                    rows=int(sample.sum()),
                    warm_matches=int(trial_counts[sample].sum()),
                    cold_matches=0,
                )
            )
    pooled = aggregate(movements, ['reference', 'outcome', 'axis', 'subset'], TURN)
    return dict(eligibility=support, turnover=pooled, exposure=cohort)


TURN = [
    'entities',
    'rows',
    'changed_slots',
    'changed_pairs',
    'distinct_before',
    'distinct_after',
    'repeat_before',
    'repeat_after',
]


def swap(records):
    gates = []
    traces = []
    movement = []
    distance = []
    slots = []
    for role in records:
        a, b = role['A'], role['B']
        distance.extend([dict(A=a, B=b, **item) for item in role['distances']])
        for state, info in [*(('full', record) for record in role['runs']), ('clean', role['filtered'])]:
            index = dict(A=a, B=b, graph=state, seed=info['seed'])
            slots.append(dict(**index, **info['plan']))
            for group in info['gates']:
                row = {k: v for k, v in group.items() if isinstance(v, int)}
                gates.append(dict(**index, **row, immobile=int(group['accepted'] == 0)))
            traces.extend([dict(**index, **x) for x in info['trace']])
            movement.extend([dict(**index, **x) for x in info['turnover']])
    by = aggregate(movement, ['graph', 'seed', 'unit', 'outcome', 'axis', 'subset'], TURN)
    check = aggregate(
        gates,
        ['graph', 'seed', 'outcome'],
        ['training', 'movable', 'unvisited', 'frozen', 'accepted', 'proposed', 'immobile'],
    )
    time = aggregate(
        traces,
        ['graph', 'seed', 'outcome', 'sweep'],
        ['eligible', 'mobile', 'proposals', 'accepted', 'touched', 'changed_slots', 'changed_unique'],
    )
    gaps = aggregate(distance, ['first', 'second', 'outcome'], ['rows', 'changed_pairs', 'changed_slots'])
    return dict(
        occupancy=slots,
        mobility=gates,
        acceptance=check,
        mixing=time,
        chain_distances=gaps,
        turnover=by,
        networks=movement,
    )


def run(kind, pin):
    card, _ = L.check(kind, pin)
    folder = L.SOURCE / L.DIRECTORY[kind]
    assert c.digest(folder / 'roles.json') == card['roles']
    rows = c.read(folder / 'roles.json')['roles']
    report = (cold if kind == 'cold' else swap)(rows)
    target = L.path(kind).parent / 'diagnostics'
    target.mkdir()
    files = {}
    for k, vs in report.items():
        assert all(list(h) == list(vs[0]) for h in vs)
        file = target / (k + '.tsv')
        L.D.save_rows(file, vs)
        files[file.name] = dict(sha256=c.digest(file), rows=len(vs))
    L.D.save_json(
        target / 'manifest.json',
        dict(study=kind, source=card['source'], decision=pin, eligibility=card['roles'], outcomes=0, files=files),
    )
    print('Verified', kind, len(files), sum(v['rows'] for v in files.values()), c.digest(target / 'manifest.json'))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('kind', choices=['cold', 'swap'])
    ap.add_argument('--seal', required=True)
    arg = ap.parse_args()
    run(arg.kind, arg.seal)
