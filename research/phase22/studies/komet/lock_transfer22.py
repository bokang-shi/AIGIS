"""Seal two pre-outcome receptor assignments on every matched score family."""

import argparse
from pathlib import Path
import os
import numpy as np

import locks_km22 as prior
import locks_routekm22 as allocation
import decision_uncertainty22 as S

c, D, h = prior.c, prior.D, prior.h
N, V, TR = prior.N, prior.V, prior.TR
FOLDER = prior.study.ROOT / 'transfer/locked'
ARMS = (
    'komet_mean',
    'komet_conservative',
    'komet_full',
    'specific_mean',
    'ranking_mean',
    'specific_full',
    'ranking_full',
    'both_mean',
    'both_full',
)
SCHEMES = ('gap', 'eight', 'nearest', 'own', 'agree', 'disagree')
COSTS = (1629, 2338)
ANCHORS = ('A', 'B', 'hash', 'average')


def selectors(pack, original):
    t = pack['t']
    anchor, maximum, eight = allocation.affinities(pack)
    K = original['proteins'].astype('d')
    assert np.all(np.diag(K) > 0) and np.array_equal(K, K.T)
    K /= np.sqrt(np.outer(np.diag(K), np.diag(K)))
    assert K.max() < 1 + 1e-7 and K.min() > 0 and np.allclose(np.diag(K), 1)
    membership = np.unique(t[:TR])
    value = {}
    for arm in ('A', 'B'):
        x = pack[arm]
        result = np.full(len(K), np.nan)
        donors = x[membership]
        for i in range(5):
            hidden = np.flatnonzero(x == i)
            seen = membership[donors != i]
            assert not np.intersect1d(hidden, seen).size
            q = K[np.ix_(hidden, seen)]
            best = np.partition(q, -8, axis=1)[:, -8:]
            result[hidden] = np.sqrt(np.square(best).mean(1))
        assert np.isfinite(result).all() and result.min() > 0
        value[arm] = result
    own = value['A'] - value['B']
    scores = dict(
        gap=np.where(abs(maximum) >= 0.05, maximum, 0),
        eight=eight,
        nearest=maximum,
        own=own,
        agree=np.where(eight * own > 0, eight, 0),
        disagree=np.where(eight * own < 0, eight, 0),
    )
    assert tuple(scores) == SCHEMES
    assignment = np.column_stack([np.sign(x).astype('i4') for x in scores.values()])
    nearest = np.column_stack([pack[arm + '_signals'][TR:, 3, :].max(1) for arm in ('A', 'B')]).astype('d')
    frequency = nearest.mean(1)
    np.testing.assert_array_equal(nearest[:, 0] - nearest[:, 1], maximum[t[TR:]])
    primary = allocation.routes(anchor, maximum, eight)
    for i, up, down in ((0, 'prefer', 'avoid'), (1, 'eight', 'opposite_eight'), (2, 'nearest', 'further')):
        for key, sign in ((up, 1), (down, -1)):
            np.testing.assert_array_equal(
                np.where(assignment[:, i] == 0, anchor, assignment[:, i] == sign), primary[key]
            )
    return dict(signs=assignment[t[TR:]], fallback=anchor[t[TR:]], means=frequency)


def choose(tie, signs, a, b):
    assert a.shape == b.shape == tie.shape == (N + V,)
    plans = dict(A=a, B=b, hash=np.where(tie, a, b), average=(a + b) * 0.5)
    for i, kind in enumerate(SCHEMES):
        s = signs[:, i]
        for tag, val in (('high', 1), ('low', -1)):
            plans[kind + '_' + tag] = np.where(s == 0, plans['hash'], np.where(s == val, a, b))
        left, right = (plans[kind + '_' + k] for k in ('high', 'low'))
        np.testing.assert_array_equal(left[s == 0], right[s == 0])
        np.testing.assert_allclose((left + right)[s != 0], (a + b)[s != 0], atol=1e-15, rtol=0)
    assert list(plans)[:4] == list(ANCHORS)
    return plans


def decisions(scores, y):
    assert scores.shape[0] == N + V and y.shape == (V,)
    m = len(scores.T)
    cut = np.full(m, np.nan)
    outcome = np.zeros((m, N), bool)
    weights = np.empty((m, len(COSTS), N))
    for i, x in enumerate(scores.T):
        cut[i] = S.Order(x[:V]).cutoff(np.ones((1, V)), y)[0]
        outcome[i] = x[V:] >= cut[i]
        order = S.Order(x[V:])
        for k, cost in enumerate(COSTS):
            policy = order.prefix(np.ones((1, N)), np.array([cost]))
            weights[i, k] = order.evaluate(policy, x[V:][None, :])[0]
        np.testing.assert_allclose(weights[i].sum(1), COSTS, atol=1e-10, rtol=0)
    assert np.isfinite(cut).all() and np.all((weights >= 0) & (weights <= 1))
    assert np.all((outcome.sum(1) > 0) & (outcome.sum(1) < N))
    return dict(cut=cut, outcome=outcome, weights=weights)


def build(parent):
    card, all_scores = prior.restore(parent)
    pack = h.load()
    original = prior.bridge.earlier(pack)
    signs = selectors(pack, original)
    campaigns = {}

    def find(key):
        return all_scores['scores'][:, card['methods'].index(key)]

    for label in ARMS:
        tab = choose(signs['fallback'], signs['signs'], find('A_' + label), find('B_' + label))
        for k, v in tab.items():
            campaigns[label + '--' + k] = v
    scores = np.column_stack(list(campaigns.values()))
    outcomes = decisions(scores, D.validation())
    for label in ARMS:
        for arm in ('A', 'B'):
            j = card['methods'].index(arm + '_' + label)
            q = list(campaigns).index(label + '--' + arm)
            np.testing.assert_array_equal(outcomes['outcome'][q], all_scores['decisions'][:, 0, j])
    arrays = dict(scores=scores, **signs, **outcomes)
    assert scores.shape == (8108, 144) and np.isfinite(scores).all()
    lock = dict(
        source=c.digest(Path(__file__)),
        parent=parent,
        reviewed=False,
        methods=list(campaigns),
        scores={k: c.vector(v) for k, v in campaigns.items()},
        vectors={k: c.vector(v) for k, v in arrays.items()},
        reference=c.digest(c.HERE / 'TRANSFER.md'),
        prior_assignment=c.digest(c.HERE / 'locks_routekm22.py'),
        primary='komet_mean--eight',
        metric='protein_macro',
        costs=list(COSTS),
        assessment=N,
    )
    return lock, arrays


def issue(parent):
    assert __debug__ and 'F5_REVIEW' not in os.environ and not FOLDER.exists()
    lock, arrays = build(parent)
    FOLDER.mkdir(parents=True, exist_ok=False)
    c.save(FOLDER / 'scores.npz', arrays)
    c.save(FOLDER / 'lock.json', dict(lock, out=c.digest(FOLDER / 'scores.npz')))
    print('Issued', len(lock['methods']), c.digest(FOLDER / 'lock.json'))


def check(seal):
    assert __debug__ and seal == c.digest(FOLDER / 'lock.json')
    lock = c.read(FOLDER / 'lock.json')
    assert lock['out'] == c.digest(FOLDER / 'scores.npz')
    card, arrays = build(lock['parent'])
    assert lock == dict(card, out=lock['out'])
    with np.load(FOLDER / 'scores.npz', allow_pickle=False) as z:
        assert set(z.files) == set(arrays)
        for k, x in arrays.items():
            np.testing.assert_array_equal(z[k], x)
    return lock, arrays


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--parent', required=True)
    with prior.study.train.threadpool_limits(1):
        issue(p.parse_args().parent)
