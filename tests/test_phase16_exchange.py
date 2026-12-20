"""Synthetic checks for transfer using opposite receptor preferences."""

import unittest

import numpy as np
from aigis.phase16.exchange import Exchange, score


class TestExchange(unittest.TestCase):
    def setUp(self):
        # The first and second drugs favour opposite receptors. The third
        # drug has ambiguous observations on receptor 0 and should drop.
        self.x = Exchange.build(
            np.repeat([0, 1, 2], [2, 2, 3]),
            [0, 1, 0, 1, 0, 0, 1],
            [1, 0, 0, 1, 1, 0, 1],
            [4] * 7,
        )

    def test_differences(self):
        v = self.x.project(self.x.contrast())
        np.testing.assert_allclose(v, 0.5 * np.array([[1, -1], [-1, 1]]))
        X = np.array([[0.72, 0.35], [0.21, 0.65]])
        R = np.array([[1.0, 0.4], [0.1, 0.8]])
        a = np.array([0, 0, 1, 1])
        b = np.array([0, 1, 0, 1])
        h = score(X, R, v, a, b)
        np.testing.assert_allclose(h, 0.5 * (X[a, 0] - X[a, 1]) * (R[b, 0] - R[b, 1]))
        np.testing.assert_allclose(h, score(X + 2.0, R - 5.0, v, a, b))
        np.testing.assert_allclose(-h, score(X, R[:, ::-1], v, a, b))

    def test_endpoint(self):
        e = Exchange.build([0, 0, 1, 1], [0, 1, 0, 1], [1, 0, 0, 1], [0, 0, 2, 2])
        np.testing.assert_array_equal(e.contrast(), [0, 0])
        with self.assertRaises(ValueError):
            Exchange.build([0, 0], [0, 1], [1, 0], [0, 1])

    def test_decomposition(self):
        r = Exchange.build(
            np.repeat([0, 1, 2], 2), [0, 1] * 3, [1, 0, 0, 1, 0, 1], [2] * 6
        )
        np.testing.assert_allclose(
            r.contrast("raw"), r.contrast("prior") + r.contrast("residual")
        )
        np.testing.assert_allclose(r.project(r.contrast()).sum(0), np.zeros(2))
