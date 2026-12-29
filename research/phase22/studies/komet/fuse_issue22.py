"""Seal held-receptor decision and confidence policies before opening reviewed outcomes."""

import argparse
import os
import numpy as np
import fuse_train22 as t
import locks_km22 as previous
import decision_uncertainty22 as S

a, c, D, f = t.a, t.c, t.D, t.f
T, V, N = t.T, t.V, t.N
COSTS = (1629, 1842, 2338)
COVERAGE = (5, 10, 20, 30, 40, 50, 60, 75, 90)
ANCHORS = ('Komet', 'Komet_fresh') + tuple(
    k + '_' + tag for k in t.SIDES for tag in ('both_full', 'both_half', 'komet_mean', 'komet_full')
)
FOLDER = t.ROOT / 'locked'
PRIMARY = ('B_dual', 'B_replica')


def comparison():
    pairs = []
    for side in t.SIDES:
        tag = side + '_'
        for method, reference in (
            ('dual', 'replica'),
            ('self', 'replica'),
            ('dual', 'self'),
            ('support', 'dual'),
            ('support', 'rotated'),
            ('support', 'self'),
            ('replica', 'both_full'),
            ('dual', 'both_full'),
            ('support', 'both_full'),
            ('self', 'both_full'),
            ('dual', 'komet_full'),
            ('support', 'komet_full'),
            ('pool', 'rank_aigis'),
            ('pool', 'rank_komet'),
            ('prefer', 'pool'),
            ('prefer', 'reverse'),
            ('boundary', 'pool'),
            ('pool', 'both_full'),
            ('rank_komet', 'komet_mean'),
        ):
            pairs.append((tag + method, tag + reference))
        pairs += [(tag + m, 'Komet') for m in ('dual', 'support', 'self', 'pool')]
    return pairs


def kind(tag):
    if tag in ('Komet', 'Komet_fresh'):
        return 'external_Komet'
    side, which = tag.split('_', 1)
    assert side in t.SIDES
    if which in f.ASSISTED:
        return 'Komet_assisted'
    if which in ('rank_komet', 'komet_mean'):
        return 'matched_Komet'
    if which == 'komet_full':
        return 'Komet_plus_calibration'
    assert which in ('both_full', 'both_half', 'replica', 'self', 'rank_aigis')
    return 'AIGIS_only'


def policy(score, labels):
    v = score[:V]
    cut = S.Order(v).cutoff(np.ones((1, V)), labels)[0]
    assert np.isfinite(cut)
    return cut


def coverage(score, cut):
    strength = np.abs(f.mid(score, score[:V]) - float(f.mid(np.array([cut]), score[:V])[0]))
    desired = (np.asarray(COVERAGE) * V + 50) // 100

    def issue(values):
        choices = np.sort(values[:V])[::-1][desired - 1]
        counts = values[None, :] >= choices[:, None]
        actual = counts[:, :V].sum(1)
        assert np.all(actual >= desired) and np.all((values[None, :V] > choices[:, None]).sum(1) < desired)
        assert np.all(np.diff(choices) <= 0)
        return choices, counts

    alpha, calls = issue(score)
    beta, kept = issue(strength)
    return alpha, beta, calls, kept


def plan(scores, cells, labels):
    matrix = np.column_stack(list(scores.values()))
    blocks = np.stack(list(cells.values()))
    assert matrix.shape == (V + N, len(scores)) and blocks.shape == (len(cells), 9, V + N)
    cut = np.array([policy(x, labels) for x in matrix.T])
    decisions = (matrix >= cut[None, :]).T
    cell_cut = np.array([[policy(x, labels) for x in grid] for grid in blocks])
    threshold, level, calls, kept = map(np.stack, zip(*(coverage(s, z) for s, z in zip(matrix.T, cut, strict=True))))
    budget = np.array([[S.L.calls(x[V:], q) for q in COSTS] for x in matrix.T])
    np.testing.assert_allclose(budget.sum(2), np.tile(COSTS, (len(scores), 1)), atol=1e-10, rtol=0)
    return dict(
        scores=matrix,
        cut=cut,
        flags=decisions,
        blocks=blocks,
        cell_cut=cell_cut,
        level=level,
        threshold=threshold,
        retained=kept,
        calls=calls,
        weights=budget,
    )


def source():
    return dict(
        method=t.fixed(),
        source=c.digest(c.HERE / 'fuse_issue22.py'),
        coverage=c.digest(c.HERE / 'COVERAGE.md'),
        receipts={k: c.digest(t.ROOT / 'models' / k / 'receipt.json') for k in f.BRANCHES},
    )


def compose(parent):
    base, pack = previous.restore(parent)

    def find(key):
        return pack['scores'][:, base['methods'].index(key)]

    ledger = {k: find(k) for k in ANCHORS}
    cells = {}
    data = t.inputs(True)
    for arm in f.BRANCHES:
        pred, grid = t.loaded(data, arm)
        ledger.update(pred)
        cells.update(grid)
    p, affinity, external, receipt, groups, registry = data
    for k in t.SIDES:
        rank = f.pooling(p, k, external[k], affinity[k], groups, registry)
        for tag, prediction in rank.items():
            ledger[k + '_' + tag] = prediction
    assert len(ledger) == 32 and len(cells) == 10
    labels = D.validation()
    payload = plan(ledger, cells, labels)
    for j, k in enumerate(ANCHORS):
        idx = base['methods'].index(k)
        np.testing.assert_array_equal(payload['flags'][j, V:], pack['decisions'][:, 0, idx])
        np.testing.assert_array_equal(payload['weights'][j, 0], pack['decisions'][:, 1, idx])
    info = dict(
        source=source(),
        parent=parent,
        development_only=True,
        reviewed=False,
        training=T,
        validation=V,
        application=N,
        validation_digest=c.vector(labels),
        names=list(ledger),
        identity={k: kind(k) for k in ledger},
        cells=list(cells),
        budgets=list(COSTS),
        fractions=list(COVERAGE),
        primary=list(PRIMARY),
        comparisons=[list(a) for a in comparison()],
        scores={k: c.vector(v) for k, v in ledger.items()},
        vectors={k: c.vector(v) for k, v in payload.items()},
    )
    assert all(k in ledger for pair in comparison() for k in pair) and PRIMARY in comparison()
    return info, payload


def issue(parent):
    assert __debug__ and 'F5_REVIEW' not in os.environ and not FOLDER.exists()
    card, arrays = compose(parent)
    FOLDER.mkdir(exist_ok=False)
    a.h.cfg.save(FOLDER / 'scores.npz', arrays)
    a.h.cfg.save(FOLDER / 'lock.json', {**card, 'out': c.digest(FOLDER / 'scores.npz')})
    print(
        'Issued',
        len(card['names']),
        'scores and',
        len(card['cells']) * 9,
        'cell diagnostics',
        c.digest(FOLDER / 'lock.json'),
    )


def check(pin):
    assert __debug__ and pin == c.digest(FOLDER / 'lock.json')
    card = c.read(FOLDER / 'lock.json')
    assert card['out'] == c.digest(FOLDER / 'scores.npz') and not card['reviewed']
    plan0, numerical = compose(card['parent'])
    assert card == {**plan0, 'out': card['out']}
    with np.load(FOLDER / 'scores.npz', allow_pickle=False) as z:
        assert set(z.files) == set(numerical)
        for name, values in numerical.items():
            np.testing.assert_array_equal(values, z[name])
    return card, numerical


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--matched', required=True)
    with a.train.threadpool_limits(1):
        issue(p.parse_args().matched)
