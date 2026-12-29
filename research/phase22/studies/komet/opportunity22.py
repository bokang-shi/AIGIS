"""Lock opportunity floors and measure training-distance masks without assessment labels."""

import argparse
import os
from pathlib import Path

import numpy as np

import reciprocal_issue22 as L

D, c, S, T, V, N = L.D, L.c, L.S, L.T, L.V, L.N
ROOT = L.ROOT / 'budget_audit'
METHODS = ('Komet', 'B_both_full', 'scores', 'support', 'rank', 'tail')
HALVES = (0, 1, 2, 3)
PRIMARY = ('support', 'novel_connectivity_training', 1629, 2)


def minimum(cost, n, size, halves):
    assert 0 < n < size and 0 < cost <= size and halves in HALVES
    result = (halves * cost * n + size) // (2 * size)
    assert 0 <= result <= min(n, cost)
    return result


def policy(score, mask, cost, halves):
    n = int(mask.sum())
    q = minimum(cost, n, len(score), halves)
    free = S.L.calls(score, cost)
    old = free[mask].sum()
    if old >= q - 1e-12:
        return q, free
    out = np.zeros_like(free)
    out[mask] = S.L.calls(score[mask], q)
    out[~mask] = S.L.calls(score[~mask], cost - q)
    assert np.min(out[mask] - free[mask]) >= -1e-12 and np.max(out[~mask] - free[~mask]) <= 1e-12
    assert abs(out.sum() - cost) < 1e-10
    return q, out


def groups():
    d, t, g, _ = D.packet()
    assert not np.intersect1d(t[-N:], t[:-N]).size
    with np.load(D.check('core', 'protein.npz'), allow_pickle=False) as z:
        x = z['bits'][:, 0, :]
    assert x.shape == (4510, 256) and x.dtype == np.uint8
    reference = np.unique(d[:T])
    target = np.setdiff1d(np.unique(d[-N:]), reference)
    gram = D.gram('c0')
    pop = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1).astype('u1')
    total = pop[x].sum(1, dtype='i4')
    values = np.ones(len(x))
    known = x[reference]
    error = 0.0
    for j in target:
        count = pop[known & x[j]].sum(1, dtype='i4')
        union = total[j] + total[reference] - count
        assert union.min() > 0
        tanimoto = count / union
        error = max(error, np.max(np.abs(gram[j, reference] - tanimoto)))
        values[j] = tanimoto.max()
    assert error < 1e-6
    sim = values[d[-N:]]
    same = np.isin(d[-N:], d[:T])
    assert (sim[same] == 1).all()
    masks = {
        'novel_connectivity_training': ~np.isin(g[-N:], g[:T]),
        'connectivity_in_neither': ~np.isin(g[-N:], g[:-N]),
        'novel_SMILES_training': ~same,
        'below_050': sim < 0.50,
        'below_040': sim < 0.40,
    }
    assert [int(a.sum()) for a in masks.values()] == [172, 99, 180, 84, 55]
    proof = dict(
        source=len(reference),
        queries=len(target),
        pairs=len(target) * len(reference),
        max_error=float(error),
        identity='same sequence omitted from train and validation',
        molecular='Tanimoto from 2048 archived Morgan radius 2 bits versus training SMILES only',
    )
    return masks, sim, proof


def issue(parent):
    book, prior = L.check(parent)
    masks, sim, proof = groups()
    methods = [book['names'].index(a) for a in METHODS]
    score = prior['scores'][V:, methods].T.copy()
    w = np.empty((len(METHODS), len(masks), len(book['budgets']), len(HALVES), N))
    floors = np.empty(w.shape[1:-1], dtype='i4')
    for i, x in enumerate(score):
        for j, m in enumerate(masks.values()):
            for k, cost in enumerate(book['budgets']):
                for h in HALVES:
                    floors[j, k, h], w[i, j, k, h] = policy(x, m, cost, h)
                np.testing.assert_array_equal(w[i, j, k, 0], prior['weights'][methods[i], k])
    arrays = dict(weights=w, floors=floors, groups=np.stack(list(masks.values())), similarity=sim, scores=score)
    spec = dict(
        parent=parent,
        program=c.digest(Path(__file__)),
        plan=c.digest(c.HERE / 'OPPORTUNITY.md'),
        primary=list(PRIMARY),
        names=list(METHODS),
        budgets=book['budgets'],
        groups=list(masks),
        halves=list(HALVES),
        proof=proof,
        vectors={k: c.vector(v) for k, v in arrays.items()},
    )
    return spec, arrays


def lock(parent):
    assert __debug__ and 'F5_REVIEW' not in os.environ and not ROOT.exists()
    spec, arr = issue(parent)
    ROOT.mkdir()
    c.save(ROOT / 'opportunity.npz', arr)
    c.save(ROOT / 'lock.json', {**spec, 'out': c.digest(ROOT / 'opportunity.npz')})
    print(spec['proof'], c.digest(ROOT / 'lock.json'))


def check(pin):
    assert __debug__ and c.digest(ROOT / 'lock.json') == pin
    card = c.read(ROOT / 'lock.json')
    spec, arr = issue(card['parent'])
    assert {**spec, 'out': c.digest(ROOT / 'opportunity.npz')} == card
    with np.load(ROOT / 'opportunity.npz', allow_pickle=False) as z:
        for k, v in arr.items():
            np.testing.assert_array_equal(v, z[k])
    return card, arr


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--parent', required=True)
    with L.a.train.threadpool_limits(1):
        lock(p.parse_args().parent)
