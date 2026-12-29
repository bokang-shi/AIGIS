"""Verify every path forecast against the original graph omissions and lock the threshold choices."""

from pathlib import Path
import argparse
import os
import numpy as np
import degree_issue22 as previous
import path_train22 as train

T, V, N, D, c, S = previous.T, previous.V, previous.N, previous.D, previous.c, previous.S
L = previous.L
p = train.p
ROOT = previous.ROOT.parent / 'degreePathA'
LOCATION = ROOT / 'locked'
REFERENCE = ('Komet', 'B_both_full', 'support', 'tail', 'paired')
PRIMARY = (('graph', 'null_graph'), ('dual_walk', 'dual_control'))


def comparisons():
    pairs = [
        *PRIMARY,
        ('graph_walk', 'graph_control'),
        ('graph', 'expected'),
        ('graph', 'graph_one'),
        ('graph', 'graph_other'),
        ('graph', 'reports'),
        ('graph', 'sampled'),
        ('reports', 'sampled'),
        ('graph', 'margins'),
        ('margins', 'chemical'),
        ('margins', 'receptor'),
        ('chemical', 'receptor'),
        ('walk', 'null_walk'),
        ('walk', 'one'),
        ('return', 'one'),
        ('nonreturn', 'one'),
        ('walk', 'nonreturn'),
        ('walk', 'return'),
        ('graph_walk', 'graph'),
        ('graph_walk', 'walk'),
        ('graph_blend', 'graph_walk'),
        ('dual_walk', 'dual'),
        ('dual_probability', 'dual_walk'),
        ('dual_consensus', 'dual_walk'),
        ('dual_probability_lower', 'dual_probability'),
        ('dual_walk_lower', 'dual_walk'),
        ('dual', 'graph'),
        ('dual_walk', 'graph_walk'),
    ]
    for model in p.ARMS + p.POOLS:
        for ref in ('Komet', 'B_both_full', 'paired'):
            pairs.append((model, ref))
    assert len(pairs) == len(set(pairs))
    return pairs


def verify():
    book = c.read(ROOT / 'receipt.json')
    definition = c.read(ROOT / 'design.json')
    expected = train.signature()
    assert set(definition) == set(expected) | {'kernels'} and definition['kernels'] == previous.KERNELS
    assert all(definition[k] == v for k, v in expected.items() if k != 'versions')
    assert book['design'] == c.digest(ROOT / 'design.json')
    assert book['topology'] == c.digest(ROOT / 'topologies.json') and book['predictions'] == c.digest(
        ROOT / 'scores.npz'
    )
    old, _, oldroles = train.prior(previous.ROOT)
    cards = c.read(ROOT / 'topologies.json')
    assert cards['design'] == book['design']
    assert len(cards['roles']) == len(oldroles) == 25
    inputs = L.train.f.packet()
    groups = L.train.f.partitions(inputs)
    with np.load(ROOT / 'scores.npz', allow_pickle=False) as z:
        assert set(z.files) == set(p.ARMS + p.POOLS)
        estimates = {k: z[k] for k in p.ARMS + p.POOLS}
    assert book['vectors'] == {k: c.vector(v) for k, v in estimates.items()}
    assert all(v.shape == (V + N,) and np.isfinite(v).all() and v.min() > 0 and v.max() < 1 for v in estimates.values())
    population = 0
    for i, j in train.t.ROLES:
        idx = i * 5 + j
        role = cards['roles'][idx]
        older = oldroles[idx]
        assert role['A'] == i and role['B'] == j
        bank, q, _ = train.e.schema(inputs, i, j)
        assert older['fit'] == role['fit'] == c.vector(bank.astype('i4'))
        assert older['query'] == role['query'] == c.vector(q.astype('i4'))
        assert len(role['profiles']) == 2
        y = inputs['y'][bank]
        for k, entry in enumerate(role['profiles']):
            data = bank[y == k]
            assert entry['outcome'] == k and len(data) == entry['training']
            assert entry['proteins'] == len(np.unique(inputs['t'][data]))
            assert 0 < entry['edges'] <= len(data) and 0 < entry['control_edges'] <= len(data)
        key = f'{i}_{j}'
        cell = book['cells'][key]
        assert cell['receiver'] == [i, j] and cell['reference'] == old['cells'][key]['reference']
        assert cell['weights'] == old['cells'][key]['weights'] and cell['query'] == old['cells'][key]['query']
        q = groups[i, j][1]
        assert cell['outputs'] == {k: c.vector(v[q - T]) for k, v in estimates.items()}
        assert set(cell['models']) == set(p.ARMS)
        for method, item in cell['models'].items():
            assert item['fields'] == p.WIDTH[method] and item['models'] == len(p.m.SEEDS)
            population += item['models']
    assert population == book['models'] == expected['number_models']
    target = inputs['t'][T:]
    for j in np.unique(target):
        assert np.ptp(estimates['receptor'][target == j]) == 0
    return estimates


def issue(parent):
    old, arr = previous.check(parent)
    scores = {k: arr['scores'][:, old['names'].index(k)] for k in REFERENCE}
    new = verify()
    for name in ('graph', 'dual'):
        np.testing.assert_array_equal(new[name], arr['scores'][:, old['names'].index(name)])
    scores.update(new)
    labels = D.validation()
    matrix = np.column_stack(list(scores.values()))
    cut = np.array([L.shared.policy(x, labels) for x in matrix.T])
    flags = (matrix >= cut[None, :]).T
    alpha, beta, calls, kept = map(
        np.stack, zip(*(L.shared.coverage(x, u) for x, u in zip(matrix.T, cut, strict=True)))
    )
    weights = np.stack([[S.L.calls(x[V:], q) for q in L.shared.COSTS] for x in matrix.T])
    np.testing.assert_allclose(weights.sum(2), np.tile(L.shared.COSTS, (len(scores), 1)), atol=1e-9, rtol=0)
    for name in (*REFERENCE, 'graph', 'dual'):
        i = list(scores).index(name)
        j = old['names'].index(name)
        np.testing.assert_array_equal(flags[i], arr['flags'][j])
        np.testing.assert_array_equal(weights[i], arr['weights'][j])
    arrays = dict(
        scores=matrix, cut=cut, flags=flags, threshold=alpha, level=beta, calls=calls, retained=kept, weights=weights
    )
    identity = {
        k: (
            old['identity'][k]
            if k in REFERENCE
            else ('with_AIGIS_offset' if k in p.EXTENDED or k.startswith('dual_') else 'standalone')
        )
        for k in scores
    }
    info = dict(
        parent=parent,
        algorithm=c.digest(Path(__file__)),
        models=c.digest(ROOT / 'receipt.json'),
        names=list(scores),
        identity=identity,
        primary=[list(k) for k in PRIMARY],
        pairs=[list(k) for k in comparisons()],
        training=T,
        validation=V,
        application=N,
        labels=c.vector(labels),
        reviewed=False,
        budgets=list(L.shared.COSTS),
        coverage=list(L.shared.COVERAGE),
        scores={k: c.vector(v) for k, v in scores.items()},
        vectors={k: c.vector(v) for k, v in arrays.items()},
    )
    return info, arrays


def lock(parent):
    assert __debug__ and 'F5_REVIEW' not in os.environ and not LOCATION.exists()
    card, arr = issue(parent)
    LOCATION.mkdir()
    c.save(LOCATION / 'scores.npz', arr)
    c.save(LOCATION / 'lock.json', {**card, 'out': c.digest(LOCATION / 'scores.npz')})
    print(
        'Closed',
        len(card['names']),
        'path scores',
        len(card['pairs']),
        'paired effects',
        c.digest(LOCATION / 'lock.json'),
    )


def check(seal):
    assert __debug__ and c.digest(LOCATION / 'lock.json') == seal
    item = c.read(LOCATION / 'lock.json')
    card, arr = issue(item['parent'])
    assert {**card, 'out': c.digest(LOCATION / 'scores.npz')} == item
    with np.load(LOCATION / 'scores.npz', allow_pickle=False) as z:
        for k, v in arr.items():
            np.testing.assert_array_equal(z[k], v)
    return item, arr


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--parent', required=True)
    with L.a.train.threadpool_limits(1):
        lock(parser.parse_args().parent)
