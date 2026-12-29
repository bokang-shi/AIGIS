"""Independent unit checks for expected mass, reassignment, symmetric fields and serialized fitting."""

import argparse
from itertools import permutations
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import degree_edges22 as e


def test_permutation():
    x = np.array([[0.4, 0.8, 0.1, 0.6, 0.55], [0.7, 0.42, 0.52, 0.61, 0.21]], 'd')
    z = np.array([[0.8, 0.3, 0.5, 0.1, 0.7], [0.1, 0.12, 0.31, 0.98, 0.22]], 'd')
    mask = np.array([[False, True, True, True, False], [True, False, True, True, True]])
    order = np.array([3, 0, 1, 4, 2])
    for allowed in (None, mask):
        y = e.permute(z, allowed, order)
        for j in range(len(x)):
            kept = allowed[j] if allowed is not None else np.ones(5, bool)
            np.testing.assert_array_equal(y[j, kept], z[j, order[kept[order]]])
            if allowed is not None:
                assert np.all(y[j, ~kept] == 0)
            a = x[j, kept]
            b = z[j, kept]
            predicted = e.moments(a[None], b[None], np.array([kept.sum()]))
            allvalues = np.array([a @ perm for perm in permutations(b)])
            np.testing.assert_allclose(predicted[0], [allvalues.mean()], rtol=1e-11)
            np.testing.assert_allclose(predicted[1], [allvalues.var()], rtol=1e-11)
            values = e.powered(x, z, allowed, order)
            for k, (s, t) in enumerate(e.POWERS):
                weights = a**s
                actual = weights @ (b**t)
                rewired = weights @ (y[j, kept] ** t)
                allvalues = np.array([weights @ (np.asarray(perm) ** t) for perm in permutations(b)])
                center = allvalues.mean()
                scale = np.sqrt(0.25 + allvalues.var())
                expected = [np.log1p(v) for v in (center, actual, rewired)]
                expected.extend(np.arcsinh((v - center) / scale) for v in (actual, rewired))
                np.testing.assert_allclose(values[j, k], expected, rtol=1e-6, atol=1e-10)


def test_fitting():
    import degree_train22 as t

    m = t.m
    rng = np.random.default_rng(7813)
    y = rng.integers(2, size=1800).astype('f')
    margins = rng.normal(size=len(y))
    h = 1e-5

    def loss(z):
        p = m.expit(z)
        return np.logaddexp(0, z) - y * z + 2 * (p - y) ** 2

    grad, hess = m.brier_component(margins, y)
    np.testing.assert_allclose((loss(margins + h) - loss(margins - h)) / (2 * h), grad, atol=2e-9)
    assert hess.min() > 0
    features = rng.normal(size=(len(y), 38)).astype('f')
    features[:, 0] += y
    geometry = rng.normal(size=(len(y), 2, *e.SHAPE)).astype('f')
    with TemporaryDirectory() as temp:
        for method in m.ARMS:
            x = m.fields(features, geometry, method)
            yswap = m.fields(features, geometry[:, ::-1], method)
            np.testing.assert_array_equal(x, yswap)
            z = x[: 16 * 5]
            task = lambda seed: m.fit(x, y, margins, z, method, seed)

            def blocked(seed):
                raise AssertionError('restart retrained a completed model')

            dest = Path(temp)
            key = dict(method=method)
            raw, a = t.record(dest, method, z, key, task)
            resumed, b = t.record(dest, method, z, key, blocked)
            np.testing.assert_array_equal(raw, resumed)
            assert a == b
            issued = m.marginalize(raw, method, margins[: len(z)], np.ones(16) / 16, 5)
            assert method in issued and (issued[method] > 0).all() and (issued[method] < 1).all()
    # Reassigned-only summaries may change only when the reassigned channel changes.
    shuffled = geometry.copy()
    shuffled[..., 1] += 1
    shuffled[..., 3] += 1
    for method in ('marginal', 'reassigned', 'null', 'reference'):
        np.testing.assert_array_equal(m.fields(features, geometry, method), m.fields(features, shuffled, method))
    for method in ('observed', 'paired', 'dual', 'proper', 'graph', 'distinct'):
        assert np.any(m.fields(features, geometry, method) != m.fields(features, shuffled, method))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--geometry', action='store_true')
    opt = ap.parse_args()
    test_permutation()
    print('Exact permutation means and variances verified', flush=True)
    if not opt.geometry:
        test_fitting()
        print('Training, reload, symmetry, restart, control and loss checks passed', flush=True)
