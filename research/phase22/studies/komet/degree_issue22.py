"""Verify every recipient role and lock the corrected scores and thresholds."""

import argparse
import os
from pathlib import Path

import numpy as np
import reciprocal_issue22 as L
import degree_train22 as t

T, V, N, D, c, S = L.T, L.V, L.N, L.D, L.c, L.S
m = t.m
ROOT = L.ROOT.parent / 'degreeA'
LOCATION = ROOT / 'locked'
REFERENCE = ('Komet', 'B_both_full', 'support', 'rank', 'tail')
PRIMARY = ('dual', 'null')
KERNELS = {
    'chemical': '1ad79ad0df8aac31f140b2bf4fbca1a407af174ff2e53ff08cafc0fdd1abad21',
    'protein': '1c09da027bd13a25b25685bb192dca37d9294fcbe6a0a7af2021bec3fa67d68e',
}


def comparisons():
    pairs = [
        PRIMARY,
        ('proper', 'dual'),
        ('dual_lower', 'dual'),
        ('proper_lower', 'proper'),
        ('consensus', 'dual'),
        ('paired', 'reassigned'),
        ('dual', 'paired'),
        ('distinct', 'paired'),
        ('paired', 'marginal'),
        ('paired', 'observed'),
        ('observed', 'marginal'),
        ('dual', 'graph'),
    ]
    for tag in m.ARMS + m.POOLS:
        for parent in ('Komet', 'B_both_full', 'reference', 'tail'):
            if parent != tag:
                pairs.append((tag, parent))
    assert len(pairs) == len(set(pairs))
    return pairs


def verified():
    record = c.read(ROOT / 'receipt.json')
    design = c.read(ROOT / 'design.json')
    spec = t.settings()
    # Exact material, transform, learner and code identity. Runtime differences are kept explicit.
    assert set(design) == set(spec) | {'kernels'} and design['kernels'] == KERNELS
    assert all(design[k] == v for k, v in spec.items() if k != 'versions')
    assert record['design'] == c.digest(ROOT / 'design.json')
    assert record['roles'] == c.digest(ROOT / 'roles.json')
    assert record['predictions'] == c.digest(ROOT / 'result.npz')
    roles = c.read(ROOT / 'roles.json')
    assert roles['design'] == record['design'] and len(roles['membership']) == 25
    prior = c.read(L.ROOT / 'receipt.json')
    p = L.train.f.packet()
    groups = L.train.f.partitions(p)
    with np.load(ROOT / 'result.npz', allow_pickle=False) as z:
        assert set(z.files) == set(m.ARMS + m.POOLS)
        values = {k: z[k] for k in m.ARMS + m.POOLS}
    assert record['vectors'] == {k: c.vector(v) for k, v in values.items()}
    assert all(v.shape == (V + N,) and np.isfinite(v).all() and v.min() > 0 and v.max() < 1 for v in values.values())
    total = 0
    footprints = np.zeros(c.SIZE, 'i4')
    for (i, j), role in zip(t.ROLES, roles['membership'], strict=True):
        source, output, _ = t.e.schema(p, i, j)
        assert role['A'] == i and role['B'] == j and role['reference'] == len(source)
        assert role['fit'] == c.vector(source.astype('i4')) and role['query'] == c.vector(output.astype('i4'))
        assert role['peak_checks'] == 4 * len(output) and role['reports'] == int(p['y'][source].sum())
        footprints[output] += 1
        cell = record['cells'][f'{i}_{j}']
        assert cell['receiver'] == [i, j]
        canonical = prior['records'][f'{i}{j}']
        assert cell['reference'] == L.train.f.trace(p, groups, i, j) == canonical['proof']
        assert cell['weights'] == canonical['weights'] and len(cell['reference']) == 16
        dest = groups[i, j][1]
        assert cell['query'] == c.vector(dest.astype('i4'))
        assert cell['outputs'] == {k: c.vector(x[dest - T]) for k, x in values.items()}
        assert set(cell['models']) == set(m.ARMS)
        for name, row in cell['models'].items():
            assert row['models'] == len(m.SEEDS)
            assert (
                row['fields']
                == dict(
                    reference=38,
                    marginal=54,
                    observed=54,
                    paired=86,
                    reassigned=86,
                    distinct=86,
                    dual=134,
                    null=134,
                    proper=134,
                    graph=96,
                )[name]
            )
            total += row['models']
    assert total == record['models'] == len(m.ARMS) * len(m.SEEDS) * 25 and np.all(footprints == 8)
    return values


def issue(parent):
    book, prior = L.check(parent)
    updated = verified()
    data = {k: prior['scores'][:, book['names'].index(k)] for k in REFERENCE}
    data.update(updated)
    labels = D.validation()
    matrix = np.column_stack(list(data.values()))
    cut = np.array([L.shared.policy(x, labels) for x in matrix.T])
    flags = (matrix >= cut[None, :]).T
    alpha, beta, calls, kept = map(
        np.stack, zip(*(L.shared.coverage(x, u) for x, u in zip(matrix.T, cut, strict=True)))
    )
    weights = np.stack([[S.L.calls(x[V:], q) for q in L.shared.COSTS] for x in matrix.T])
    np.testing.assert_allclose(weights.sum(2), np.tile(L.shared.COSTS, (len(data), 1)), atol=1e-9, rtol=0)
    for j, key in enumerate(REFERENCE):
        loc = book['names'].index(key)
        np.testing.assert_array_equal(flags[j], prior['flags'][loc])
        np.testing.assert_array_equal(weights[j], prior['weights'][loc])
    arrays = dict(
        scores=matrix, cut=cut, flags=flags, threshold=alpha, level=beta, calls=calls, retained=kept, weights=weights
    )
    identity = {k: (book['identity'][k] if k in REFERENCE else 'degree_study') for k in data}
    receipt = dict(
        parent=parent,
        algorithm=c.digest(Path(__file__)),
        models=c.digest(ROOT / 'receipt.json'),
        prior_roles=c.digest(L.ROOT / 'receipt.json'),
        names=list(data),
        identity=identity,
        primary=list(PRIMARY),
        pairs=[list(k) for k in comparisons()],
        training=T,
        validation=V,
        application=N,
        labels=c.vector(labels),
        reviewed=False,
        budgets=list(L.shared.COSTS),
        coverage=list(L.shared.COVERAGE),
        scores={k: c.vector(v) for k, v in data.items()},
        vectors={k: c.vector(v) for k, v in arrays.items()},
    )
    return receipt, arrays


def lock(parent):
    assert __debug__ and 'F5_REVIEW' not in os.environ and not LOCATION.exists()
    card, arr = issue(parent)
    LOCATION.mkdir()
    c.save(LOCATION / 'scores.npz', arr)
    c.save(LOCATION / 'lock.json', {**card, 'out': c.digest(LOCATION / 'scores.npz')})
    print('Closed', len(card['names']), 'scores', len(card['pairs']), 'effects', c.digest(LOCATION / 'lock.json'))


def check(seal):
    assert __debug__ and seal == c.digest(LOCATION / 'lock.json')
    record = c.read(LOCATION / 'lock.json')
    card, arr = issue(record['parent'])
    assert record == {**card, 'out': c.digest(LOCATION / 'scores.npz')}
    with np.load(LOCATION / 'scores.npz', allow_pickle=False) as z:
        for k, v in arr.items():
            np.testing.assert_array_equal(z[k], v)
    return record, arr


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--parent', required=True)
    with L.a.train.threadpool_limits(1):
        lock(parser.parse_args().parent)
