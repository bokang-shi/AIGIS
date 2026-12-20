"""Generated-data checks for breadth gate."""

import unittest
from importlib.util import find_spec

if any(find_spec(k) is None for k in ["numpy", "scipy"]):
    raise unittest.SkipTest("Optional numerical dependencies unavailable.")

import numpy as np

from aigis.phase17.ligands.breadth_gate import change, recombine, revise, split


class Law(unittest.TestCase):
    def test_exact_marginals(self):
        rng = np.random.default_rng(41)
        low = rng.random((41, 20))
        high = rng.random((41, 20))
        prior = rng.random((41, 1))
        prior[:2, 0] = [1.0, 0.0]
        p = (1.0 - prior) * low + prior * high
        a = prior * high / p
        x, y = split(p, a, prior)
        np.testing.assert_allclose(x[1:], low[1:])
        np.testing.assert_allclose(y[2:], high[2:])
        np.testing.assert_allclose(recombine(p, a, prior, p * 0, p * 0), p)
        u = rng.normal(size=p.shape)
        v = rng.normal(size=p.shape)
        result = recombine(p, a, prior, u, v)
        np.testing.assert_allclose(result.sum(1), p.sum(1), atol=1.0e-8)
        np.testing.assert_allclose(
            result, recombine(p, a, prior, u - 3.0, v + 2.0), atol=1.0e-8
        )
        np.testing.assert_allclose(revise(x, u).sum(1), x.sum(1), atol=1.0e-8)
        self.assertTrue(np.max(abs(change(p, result, np.ones_like(prior)))) <= 0.45)
        self.assertGreater(
            np.max(abs(revise(x, u, conserve=False).sum(1) - x.sum(1))), 0.1
        )

    def test_endpoints(self):
        p = np.array([[1, 0, 0], [0, 1, 1]], float)
        d = np.array([[1.0, 2.0, 3.0], [-1.0, -3.0, 2.0]])
        np.testing.assert_array_equal(revise(p, d), p)
        with self.assertRaises(ValueError):
            split(p, p, p)
        with self.assertRaises(ValueError):
            revise(p, d[:1])
