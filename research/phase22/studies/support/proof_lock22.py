"""Synthetic and train-only checks, independent of the withheld development panel."""

import os
import numpy as np
import review_support22 as R

L, S = R.L, R.S


def comparisons():
    assert 'F5_REVIEW' not in os.environ
    keys, prior, bank = L.earlier()
    rng = np.random.default_rng(77308)
    x = rng.normal(size=(2, 3, L.cfg.ALL)).astype('f')
    raw = L.predict(x, bank)
    assert set(raw).isdisjoint(keys)
    a = x.astype('d')
    optimum = (a.mean(1) - a.std(1)).min(0)
    prev = (bank.mean(1) - bank.std(1)).min(0)
    np.testing.assert_allclose(raw[L.CHOICE], L.expit(optimum))
    np.testing.assert_allclose(raw[L.PLUS], L.expit(0.5 * (optimum + prev)))
    rules, scores, arrays = L.decisions(keys, prior, raw)
    base = dict(methods=list(scores), policies=rules)
    names = ['Komet', 'large_lower', L.CHOICE, L.PLUS]
    y = (rng.permutation(L.TE) < R.TOTAL).astype('d')
    d, t = L.D.packet()[2], L.D.packet()[1]
    pairs = [(k, names[0]) for k in names[1:]]
    C = R.crossover(base, arrays, y, pairs)
    assert len(C) == len(pairs) * 3
    written = R.match_tables(base, arrays, y, d[-L.TE :], t[-L.TE :], pairs, draws=S.BLOCK)
    assert len(written) == len(pairs) * 3 and all(v['low'] <= v['high'] for v in written)
    result = S.assess(base, arrays, y, names, pairs, S.BLOCK)
    assert len(result) == len(pairs) * len(S.DESIGN) * len(S.COLUMNS)
    assert len(R.inherited.diagnostics(base, arrays)) == len(scores) + len(raw)
    print('Synthetic data, validation locks, previous anchors and paired sensitivity passed')


def fractional():
    x = S.Order(np.array([1.0, 0.9, 0.9, 0.9, 0.8, 0.7, 0.6, 0.6, 0.5]))
    y = np.array([1, 0, 1, 1, 0, 0, 1, 0, 0], float)
    n = len(y)
    b, p = R.required(x, np.ones((1, n)), y, 0.5)
    np.testing.assert_allclose(p, [0.5])
    np.testing.assert_allclose(b, [[2 / 2.5, 2.5, 0.5]])
    b, p = R.required(x, np.ones((1, n)), y, 0.75)
    np.testing.assert_allclose(p, [1.0])
    np.testing.assert_allclose(b, [[3 / 4, 4.0, 1.0]])
    b, p = R.required(x, np.array([[2, 1, 1, 0, 0, 2, 2, 0, 1]], float), y, 0.5)
    np.testing.assert_allclose(p, [0.5])
    np.testing.assert_allclose(b, [[2.5 / 3, 3.0, 0.5]])
    print('Tie, trailing unreported and product weights passed')


if __name__ == '__main__':
    with L.threadpool_limits(1):
        fractional()
        comparisons()
