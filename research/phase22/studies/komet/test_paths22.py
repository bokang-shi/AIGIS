"""Compare all path recurrences to exhaustive walks and verify the masked channels."""

from itertools import product
import numpy as np
import path_fields22 as f


def enumerate_paths(x, z, a):
    expected = np.zeros(5)
    for depth in (1, 3, 5):
        dimensions = [a.shape[j % 2] for j in range(depth + 1)]
        for keys in product(*(range(n) for n in dimensions)):
            strength = x[keys[0]] * z[keys[-1]]
            for j in range(depth):
                u, v = keys[j : j + 2]
                strength *= a[v, u] if j % 2 else a[u, v]
            expected[(depth - 1) // 2] += strength
            if depth > 1 and all(keys[j] != keys[j + 2] for j in range(depth - 1)):
                expected[3 + (depth - 3) // 2] += strength
    return expected


def test_path():
    left = np.array([0, 0, 1, 1, 2, 2, 2, 0])
    right = np.array([0, 1, 1, 2, 2, 0, 2, 1])
    a = f.Relation(left, right, 3, 3)
    b = f.Relation(left, right[::-1], 3, 3)
    assert np.array_equal(a.d, b.d) and np.array_equal(a.t, b.t)
    x = np.array([0.4, 0.9, 0.6])
    z = np.array([0.15, 0.82, 0.71])
    adj = a.uv.toarray()
    for extra in (a, b):
        got = extra.walk(x[:, None], z[:, None])[0]
        expected = enumerate_paths(x, z, extra.uv.toarray())
        np.testing.assert_allclose(got, expected, rtol=1e-11, atol=1e-14)
        np.testing.assert_allclose(extra.uv @ extra.stationary_right, extra.stationary_left, atol=1e-14)
        np.testing.assert_allclose(extra.vu @ extra.stationary_left, extra.stationary_right, atol=1e-14)
    altered = np.column_stack((x, x * 0, x[::-1], x))
    target = np.column_stack((z, z, z[::-1], z))
    mixed = f.evaluate(altered, target, a, b)
    np.testing.assert_array_equal(mixed[[0]], f.evaluate(x[:, None], z[:, None], a, b))
    np.testing.assert_array_equal(mixed[0], mixed[-1])
    assert np.isfinite(mixed).all() and np.any(adj > 0)


def test_controls():
    import path_model22 as p

    rng = np.random.default_rng(32)
    raw = rng.normal(size=(290, 38)).astype('f')
    degree = rng.normal(size=(290, 2, *f.e.SHAPE)).astype('f')
    nets = rng.normal(size=(290, 2, *f.SHAPE)).astype('f')
    assert set(p.WIDTH) == set(p.ARMS)
    for method in p.ARMS:
        x = p.design(method, raw, degree, nets)
        swapped = p.design(method, raw, degree[:, ::-1], nets[:, ::-1])
        np.testing.assert_array_equal(x, swapped)
        if method not in p.EXTENDED:
            np.testing.assert_array_equal(x, p.design(method, raw * 0, degree, nets))
            assert p.mode(method) == 'graph'
        if method in ('graph', 'dual'):
            np.testing.assert_array_equal(x, p.m.fields(raw, degree, method))
    nullset = nets.copy()
    nullset[..., 13:] += 2
    for method in ('dual_walk', 'graph_walk', 'walk', 'return', 'one', 'chemical', 'receptor'):
        np.testing.assert_array_equal(p.design(method, raw, degree, nets), p.design(method, raw, degree, nullset))
    for method in ('dual_control', 'graph_control', 'null_walk'):
        assert np.any(p.design(method, raw, degree, nets) != p.design(method, raw, degree, nullset))
    z = rng.normal(size=(3, 16))
    repeated = np.repeat(z[:, :, None], 37, axis=2).reshape(3, -1)
    out = p.pool(repeated, 'receptor', None, np.ones(16) / 16, 37)
    assert np.ptp(out['receptor']) == 0


if __name__ == '__main__':
    test_path()
    test_controls()
    print('All walks, repeated edges, symmetry, null and measurement-control checks passed')
