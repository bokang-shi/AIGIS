"""Exact enumeration checks on toy posterior distributions."""

import itertools
import unittest

import numpy as np
from aigis.phase16.profile_ranking import impose_marginals, moments, optimal_order
from scipy.special import expit


class TestSetLoss(unittest.TestCase):
    def test_exact_enumeration(self):
        rng = np.random.default_rng(392)
        m = 6
        k = 4
        z = rng.random((m, 3))
        pi = np.array([0.1, 0.3, 0.6])
        y = np.array(list(itertools.product([0, 1], repeat=m)))
        py = (
            np.prod(np.where(y[:, :, None], z[None, :, :], 1.0 - z[None, :, :]), axis=1)
            @ pi
        )
        d = np.maximum(y.sum(1), 1)
        first, pairs = moments(z[None], pi[None], np.arange(m)[None])
        exp_a = np.sum(y * (py / d)[:, None], axis=0)
        exp_b = y.T @ (y * (py / d)[:, None])
        np.fill_diagonal(exp_b, 0.0)
        np.testing.assert_allclose(first[0], exp_a, rtol=1.0e-12)
        np.testing.assert_allclose(pairs[0], exp_b, rtol=1.0e-12)
        order, value = optimal_order(first, pairs, budget=k)

        def expected(indices):
            found = y[:, list(indices)]
            return float(
                ((found * found.cumsum(1) / np.arange(1, k + 1)).sum(1) / d) @ py
            )

        best = max(expected(ix) for ix in itertools.permutations(range(m), k))
        self.assertAlmostEqual(best, value[0], places=12)
        self.assertAlmostEqual(best, expected(order[0]), places=12)

    def test_independent(self):
        rng = np.random.default_rng(190)
        p = rng.random((17, 64, 1))
        q = np.repeat(np.arange(10)[None, :], 17, axis=0)
        a, b = moments(p, np.ones((17, 1)), q)
        idx, _ = optimal_order(a[:, :10], b)
        np.testing.assert_array_equal(idx, np.argsort(-p[:, :10, 0], axis=1))

    def test_projection(self):
        rng = np.random.default_rng(294)
        s = rng.normal(0.0, 3.5, (11, 64, 8))
        pi = rng.dirichlet(np.ones(8), size=11)
        t = expit(rng.normal(0.0, 4.0, (11, 64)))
        z = impose_marginals(s, pi, t)
        np.testing.assert_allclose(
            (pi[:, None, :] * z).sum(2), t, atol=5.0e-11, rtol=0.0
        )
        np.testing.assert_array_equal(np.argsort(s, axis=2), np.argsort(z, axis=2))

    def test_perfect_dependence(self):
        p = np.array([[[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]])
        a, b = moments(p, np.array([[0.52, 0.48]]), np.arange(3)[None])
        order, value = optimal_order(a, b)
        self.assertEqual(int(order[0, 0]), 2)
        self.assertGreater(value[0], 0.75)


if __name__ == "__main__":
    unittest.main()
