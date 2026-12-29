"""Verify rounded, fractional and repeated allocations on tiny synthetic fixtures."""

import numpy as np

import opportunity22 as O
from review_opportunity22 import Floor


def test_rounding():
    assert [O.minimum(3, 5, 10, h) for h in O.HALVES] == [0, 1, 2, 2]
    assert [O.minimum(1629, n, 5340, 2) for n in (172, 99, 180, 84, 55)] == [52, 30, 55, 26, 17]


def test_prefix():
    x = np.array([4, 3, 3, 3, 1, 1, 1, 1, 0, 0.0])
    m = np.arange(len(x)) >= 5
    q, a = O.policy(x, m, 3, 0)
    assert q == 0
    np.testing.assert_allclose(a, [1, 2 / 3, 2 / 3, 2 / 3, 0, 0, 0, 0, 0, 0])
    q, b = O.policy(x, m, 3, 2)
    assert q == 2
    np.testing.assert_allclose(b, [1, 0, 0, 0, 0, 2 / 3, 2 / 3, 2 / 3, 0, 0])
    q, c = O.policy(-x, m, 3, 2)
    np.testing.assert_allclose(c, O.S.L.calls(-x, 3))
    w = np.array([[1] * 10, [0, 2, 2, 2, 0, 1, 1, 0, 0, 0], [2, 2, 0, 0, 2, 0, 0, 0, 0, 0]], float)
    y = np.arange(len(x)) % 2
    model = Floor(x, [m], 3)
    got = model.sample(w, y)
    assert got.shape == (3, 1, 2, 7)
    np.testing.assert_allclose(got[0, 0, :, 5], [0, 2])
    np.testing.assert_allclose(got[0, 0, :, 0], [a @ y, b @ y])
    np.testing.assert_allclose(got[1, 0, 1, 5], 2 * 0.4 * 10 / 8)
    np.testing.assert_allclose(got[2, 0, :, 5], 0)


if __name__ == '__main__':
    test_rounding()
    test_prefix()
    print('Synthetic floors passed')
