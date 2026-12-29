"""Eligibility, role and validation-only threshold replay for the F5 mechanism studies."""

import argparse
from pathlib import Path
import os
import numpy as np
import consensus_core22 as s
import cold_roles22 as r
import degree_context22 as context
import swap_graph22 as u

c, D, T, V, N = s.c, s.D, s.T, s.V, s.N
SOURCE = Path(os.environ.get('F5_KM_ARCHIVE', s.HOME)).resolve()
DIRECTORY = {'cold': 'degreeColdA', 'swap': 'degreeSwapA'}
KEYS = ('graph_one', 'graph', 'walk', 'graph_walk', 'dual_walk')
PREVIOUS = 'ae4cd511eafaf6ae97be389776def62f23382d26826a615226268e6dfb264a4f'
SHAPE = dict(
    chemical=8, receptor=8, marginal=40, direct=48, reports=60, sampled=60, joint=120, rewired=120, path_null=120
)
BASE = dict(graph_one=48, graph=96, walk=72, graph_walk=168, dual_walk=206)


def packet():
    folder = SOURCE / 'in_degrees'
    assert c.digest(folder / 'transfer.json') == r.a.IMPORT
    rec = c.read(folder / 'transfer.json')
    assert not rec['labels'] and c.digest(folder / 'transfer.npz') == rec['transfer']
    d, t, g, y = D.packet()
    with np.load(folder / 'transfer.npz', allow_pickle=False) as z:
        assert all(c.vector(z[k]) == rec['vectors'][k] for k in ('A', 'B'))
        first, second = (z[k][t] for k in ('A', 'B'))
    return dict(d=d, t=t, g=g, y=y, first=first, second=second, chemical=r.assignment(g))


def cold_pairs():
    rows = [('cold_joint', 'warm_joint'), ('cold_joint', 'cold_rewired'), ('cold_joint', 'cold_path_null')]
    for name in SHAPE:
        if name != 'joint':
            rows.append(('cold_' + name, 'warm_' + name))
    for stage in r.SETTINGS:
        for left, right in [
            ('joint', 'direct'),
            ('joint', 'chemical'),
            ('joint', 'receptor'),
            ('joint', 'marginal'),
            ('joint', 'reports'),
            ('joint', 'sampled'),
            ('reports', 'sampled'),
            ('reports', 'marginal'),
            ('sampled', 'marginal'),
            ('direct', 'marginal'),
            ('rewired', 'marginal'),
            ('marginal', 'chemical'),
        ]:
            rows.append((stage + '_' + left, stage + '_' + right))
    for name in ['rewired', 'path_null']:
        rows.append(('warm_joint', 'warm_' + name))
    return rows


def swap_pairs():
    rows = []
    for key in KEYS:
        for j in ('mean', '0', '1', '2'):
            rows.append((key, f'swap{j}_{key}'))
    rows.extend([('clean', 'clean_swap'), ('clean', 'graph_one'), ('clean_swap', 'swap0_graph_one')])
    return rows


def read_headers(branch, source):
    loc = SOURCE / DIRECTORY[branch]
    assert c.digest(loc / 'receipt.json') == source
    card = c.read(loc / 'receipt.json')
    for key, file in {'roles': 'roles.json', 'design': 'design.json', 'predictions': 'scores.npz'}.items():
        assert card[key] == c.digest(loc / file)
    design = c.read(loc / 'design.json')
    assert design['labels'] == T and design['withheld_labels'] == 0
    assert all(c.digest(c.HERE / key) == value for key, value in design['source'].items())
    assert design['kernels'] == dict(
        chemical='1ad79ad0df8aac31f140b2bf4fbca1a407af174ff2e53ff08cafc0fdd1abad21',
        protein='1c09da027bd13a25b25685bb192dca37d9294fcbe6a0a7af2021bec3fa67d68e',
    )
    assert design['seeds'] == [70517, 395441, 925891]
    roles = c.read(loc / 'roles.json')
    assert roles['design'] == card['design']
    with np.load(loc / 'scores.npz', allow_pickle=False) as z:
        assert set(z.files) == set(design['methods'])
        data = {key: z[key] for key in design['methods']}
    assert card['vectors'] == {key: c.vector(x) for key, x in data.items()}
    assert all(x.shape == (N + V,) and np.isfinite(x).all() and 0 < x.min() <= x.max() < 1 for x in data.values())
    return card, roles['roles'], design, data


def verify_cell(cell, members, query, data, widths):
    assert cell['receiver'] == list(members)
    assert cell['query'] == c.vector(query.astype('i4'))
    assert cell['outputs'] == {k: c.vector(x[query - T]) for k, x in data.items()}
    assert set(cell['models']) == set(data) == set(widths)
    for name, rec in cell['models'].items():
        assert rec['fields'] == widths[name] and rec['models'] == 3
        assert len(rec['receipt']) == len(rec['archive']) == 64


def check_cold(p, card, roles, design, data, deep):
    assert design['vectors'] == {k: c.vector(v) for k, v in p.items()}
    assert design['number_models'] == card['models'] == 6750
    assert design['widths'] == SHAPE and design['contexts'] == 64 and design['assignments'] == r.a.IMPORT
    assert design['omission'] == r.SALT and design['density'] == r.RETAIN_SEED and design['rewire'] == r.PERMUTE_SEED
    widths = {s + '_' + name: n for s in r.SETTINGS for name, n in SHAPE.items()}
    np.testing.assert_array_equal(data['cold_receptor'], data['warm_receptor'])
    counter = np.zeros(c.SIZE, 'i4')
    for key, record in zip(r.ROLES, roles, strict=True):
        cold, warm, trial, info = r.select(p, key)
        assert record['plan'] == info
        assert len(record['checks']) == 24 and len(record['values']) == 64
        if deep:
            audit = []
            for kind, bank in zip(r.SETTINGS, [cold, warm], strict=True):
                for outcome in (0, 1):
                    rows = bank[p['y'][bank] == outcome]
                    perm = r.permutation(len(rows), key, outcome)
                    stats = r.turnover(p['d'][rows], p['t'][rows], perm)
                    audit.extend([dict(reference=kind, outcome=outcome, **item) for item in stats])
            assert audit == record['checks']
        counter[trial] += 1
    assert np.all(counter == 32)
    visits = np.zeros(N + V, 'i4')
    groups = r.groups(p)
    assert len(card['cells']) == 125
    for role in r.CELLS:
        rows, q, parts = r.contexts(p, groups, role)
        index = '_'.join(map(str, role))
        cell = card['cells'][index]
        verify_cell(cell, role, q, data, widths)
        assert (
            cell['eligible'] == c.vector(rows.astype('i4'))
            and cell['examples'] == len(rows)
            and cell['targets'] == len(q)
        )
        assert cell['weights'] == [len(chunk) / len(rows) for left, right, chunk in parts]
        visits[q - T] += 1
    assert np.all(visits == 1)
    return cold_pairs()


def check_swap(p, card, roles, design, data, deep):
    assert design['models'] == card['models'] == 1650 and design['previous'] == PREVIOUS
    assert design['sweeps'] == list(u.MARKS) and design['connections'] == list(u.SEEDS)
    widths = {**BASE, **{f'swap{j}_{k}': w for k, w in BASE.items() for j in range(3)}, 'clean': 48, 'clean_swap': 48}
    folder = SOURCE / 'degreePathA'
    assert c.digest(folder / 'receipt.json') == PREVIOUS
    older = c.read(folder / 'receipt.json')
    assert c.digest(folder / 'scores.npz') == older['predictions']
    with np.load(folder / 'scores.npz', allow_pickle=False) as z:
        for k in KEYS:
            np.testing.assert_array_equal(data[k], z[k])
    members = context.partitions(p)
    assert len(roles) == len(card['cells']) == len(members) == 25
    visits = np.zeros(N + V, 'i4')
    for (i, j), rec in zip(members, roles, strict=True):
        rows = np.flatnonzero((p['first'][:T] != i) & (p['second'][:T] != j))
        trial = np.flatnonzero((p['first'] == i) ^ (p['second'] == j))
        removed = u.conflicts(p, rows)
        keep = rows[~removed]
        assert rec['A'] == i and rec['B'] == j and rec['fit'] == c.vector(rows.astype('i4'))
        assert rec['query'] == c.vector(trial.astype('i4')) and rec['retained'] == c.vector(keep.astype('i4'))
        assert rec['discarded'] == removed.sum() and len(rec['runs']) == 3
        if deep:
            _, expected = u.audit(p, rows, (i, j))
            assert all(rec[k] == w for k, w in expected.items())
            _, after = u.sample(p, keep, (i, j), u.SEEDS[0])
            assert after == rec['filtered']
        cell = card['cells'][f'{i}_{j}']
        ref = older['cells'][f'{i}_{j}']
        dest = members[(i, j)][1]
        verify_cell(cell, (i, j), dest, data, widths)
        assert cell['reference'] == ref['reference'] == context.trace(p, members, i, j)
        assert cell['weights'] == ref['weights']
        assert cell['eligible'] == len(rows) and cell['clean_rows'] == len(keep) and cell['clean'] == rec['retained']
        allocation = np.zeros(T, bool)
        allocation[keep] = True
        count = [allocation[members[k['donor_A'], k['donor_B']][0]].sum() / len(keep) for k in ref['reference']]
        assert cell['clean_weights'] == count
        visits[dest - T] += 1
    assert np.all(visits == 1)
    for key in KEYS:
        data['swapmean_' + key] = np.mean([data[f'swap{i}_{key}'] for i in range(3)], axis=0)
    return swap_pairs()


COSTS = (100, 250, 500, 1000, 1500, 1629, 1842, 2000, 2338, 2500, 3000)


def forecasts(branch, source, deep):
    p = packet()
    book, records, design, raw = read_headers(branch, source)
    pairs = (check_cold if branch == 'cold' else check_swap)(p, book, records, design, raw, deep)
    assert len(pairs) == len(set(pairs))
    y = D.validation()
    names = list(raw)
    cuts = []
    validation = []
    for k, x in raw.items():
        cutoff, calls, tp, mcc, prec, rec = (v[0] for v in s.Order(x[:V]).evaluate(np.ones((1, V)), y))
        test = x[:V] >= cutoff
        assert calls == test.sum() and tp == test @ y
        cuts.append(cutoff)
        validation.append(
            dict(
                method=k,
                reports=int(tp),
                calls=int(calls),
                precision=prec,
                recall=rec,
                mcc=mcc,
                brier=np.square(y - x[:V]).mean(),
                cut=cutoff,
            )
        )
    matrix = np.column_stack(list(raw.values()))
    levels = np.asarray(cuts)
    decisions = (matrix >= levels[None, :]).T
    weights = np.stack([[s.budget(x[V:], amount) for amount in COSTS] for x in raw.values()])
    arrays = dict(scores=matrix, cut=levels, flags=decisions, weights=weights)
    header = dict(
        kind=branch,
        source=source,
        roles=book['roles'],
        models=book['models'],
        training=T,
        validation=V,
        held=N,
        reviewed=False,
        names=names,
        budgets=list(COSTS),
        comparisons=[list(pair) for pair in pairs],
        development=validation,
        code=c.digest(Path(__file__)),
        policy=c.digest(c.HERE / 'consensus_core22.py'),
        validation_hash=c.vector(y),
        vectors={k: c.vector(v) for k, v in arrays.items()},
    )
    return header, arrays


def path(branch):
    return s.HOME / DIRECTORY[branch] / 'locked'


def issue(branch, source):
    dest = path(branch)
    assert __debug__ and 'F5_REVIEW' not in os.environ and not dest.exists() and not dest.is_relative_to(c.HERE)
    header, arrays = forecasts(branch, source, True)
    dest.mkdir(parents=True)
    c.save(dest / 'scores.npz', arrays)
    c.save(dest / 'lock.json', dict(**header, encoded=c.digest(dest / 'scores.npz')))
    print(
        branch,
        len(header['names']),
        'scores',
        len(header['comparisons']),
        'paired controls',
        c.digest(dest / 'lock.json'),
    )


def check(branch, pin):
    dest = path(branch)
    assert __debug__ and c.digest(dest / 'lock.json') == pin
    card = c.read(dest / 'lock.json')
    assert not card['reviewed'] and card['kind'] == branch
    header, arrays = forecasts(branch, card['source'], False)
    assert dict(**header, encoded=c.digest(dest / 'scores.npz')) == card
    with np.load(dest / 'scores.npz', allow_pickle=False) as z:
        assert set(z.files) == set(arrays)
        for k, v in arrays.items():
            np.testing.assert_array_equal(z[k], v)
    return card, arrays


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('kind', choices=list(DIRECTORY))
    ap.add_argument('--source', required=True)
    o = ap.parse_args()
    issue(o.kind, o.source)
