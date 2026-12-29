"""Synthetic tests of assistance, confidence handling and all joined outputs."""

from importlib import import_module
import os
from types import SimpleNamespace

import numpy as np
import fuse_read22 as R

L, a, f = R.L, R.a, R.L.f
T, V, N = R.T, R.V, R.N


def run():
    assert __debug__ and 'F5_REVIEW' not in os.environ
    rng = np.random.default_rng(137931)
    # Altering a held row of omitted affinity can never change that receptor's support.
    kernel = rng.uniform(size=(200, 200))
    outer = np.arange(200) % 5
    training = np.arange(2017) % 188
    base = f.supports(kernel, outer, training)
    denied = kernel.copy()
    denied[np.equal.outer(outer, outer)] = 100
    denied[:, 188:] = 100
    np.testing.assert_array_equal(base, f.supports(denied, outer, training))
    # The self-only model must have no dependence on Komet inputs of either class.
    archive = rng.normal(size=(2, 6, 3, 377))
    extra = rng.normal(size=(6, 3, 377))
    x, y = rng.uniform(0, 1, size=(2, 377, 2))
    z1 = f.interaction(archive, extra, x, y, 'self')
    z2 = f.interaction(archive, None, x, None, 'self')
    z3 = f.interaction(archive, extra, x, y, 'support')
    z4 = f.interaction(archive, extra, x, y, 'rotated')
    assert list(z1) == list(z2) == list(z3) == list(z4) and len(z1) == 28
    for j, k in enumerate(z1):
        np.testing.assert_array_equal(z1[k], z2[k])
        if j < 18:
            np.testing.assert_array_equal(z3[k], z4[k])
    assert not np.allclose(z3['together'], z4['together'])
    np.testing.assert_allclose(f.mid(np.array([-1, 1, 3, 4, 5]), np.array([0, 1, 1, 3, 4])), [0, 0.4, 0.7, 0.9, 1])
    q = np.arange(T, T + 300)
    rows = np.arange(2560)
    receptors = np.r_[np.arange(T) % 80, 80 + np.arange(V + N) % 100]
    primary, second = rng.normal(size=(2, len(receptors)))
    pool1 = f.opinions(primary, second, receptors, (base, x[:200]), rows, q)
    pool2 = f.opinions(second, primary, receptors, (x[:200], base), rows, q)
    np.testing.assert_allclose(pool1[[0, 1, 2, 3, 4, 5]], pool2[[1, 0, 2, 3, 4, 5]], atol=1e-14)
    reference = pool1[:, 1:]
    primary[T] = 1000
    np.testing.assert_array_equal(f.opinions(primary, second, receptors, (base, x[:200]), rows, q)[:, 1:], reference)
    # Tied margins, synthetic labels and crossed clusters.
    engine = import_module('f5_review')
    t = (np.arange(N) // 2) % 422
    d = (np.arange(N) // 2) % 770
    y = (np.arange(N) % 2).astype('d')
    v = rng.integers(0, 2, size=V).astype('d')
    predictors = list(L.ANCHORS) + [k + '_' + name for k in L.t.SIDES for name in f.BRANCHES + f.OPINIONS]
    forecasts = {k: rng.integers(0, 42, size=V + N) + 13 * np.r_[v, y] for k in predictors}
    cells = {
        k: np.stack([s + rng.integers(0, 4, size=V + N) for _ in range(9)])
        for k, s in forecasts.items()
        if k[2:] in f.BRANCHES
    }
    card = dict(names=predictors, cells=list(cells), identity={k: L.kind(k) for k in predictors})
    assert len(cells) == 10 and len(forecasts) == 32
    arr = L.plan(forecasts, cells, v)
    result = R.assessment(card, arr, y, d, t, engine)
    result.update(R.confidence(card, arr, y, v))
    result.update(R.repeat(card, arr, y, engine))
    full = np.r_[np.zeros(T), np.arange(V) % 30, t].astype('i4')
    other = np.r_[np.zeros(T), np.arange(V) % 300, d].astype('i4')
    R.D = SimpleNamespace(validation=lambda: v, packet=lambda: (None, full, other, None))
    result.update(R.product(card, arr, y, engine, draws=32, pairs=[L.PRIMARY]))
    for key, values in result.items():
        assert all(list(entry) == list(values[0]) for entry in values)
        print(key, len(values))
    assert len(result['crossed']) == 15
    print('All assistance and opportunity controls passed without experimental labels.')


if __name__ == '__main__':
    with a.train.threadpool_limits(1):
        run()
