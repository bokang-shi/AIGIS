"""Generated-data checks for challenger."""

import unittest
from importlib.util import find_spec

if any(find_spec(k) is None for k in ["numpy"]):
    raise unittest.SkipTest("Optional numerical dependencies unavailable.")

import itertools

import numpy as np

from aigis.phase17.ligands.challenger import (
    Exchanges,
    conditional_derivatives,
    conditional_marginals,
    outside,
)


class TestChallenger(unittest.TestCase):
    def test_moments(self):
        rng = np.random.default_rng(17)
        s = rng.normal(size=(20, 7))
        eligible = rng.random(s.shape) > 0.2
        eligible[0] = False
        member = rng.random(s.shape) > 0.35
        n = (member & eligible).sum(1)
        reference = np.zeros_like(s)
        for j in range(len(s)):
            ids = np.nonzero(eligible[j])[0]
            combinations = np.array(list(itertools.combinations(ids, n[j])), int)
            part = np.exp(s[j, combinations].sum(1))
            for k, w in zip(combinations, part):
                reference[j, k] += w / part.sum()
        q = conditional_marginals(s, eligible, n)
        np.testing.assert_allclose(reference, q, rtol=1.0e-11, atol=1.0e-11)
        np.testing.assert_allclose(q.sum(1), n, atol=1.0e-11)
        np.testing.assert_allclose(
            q, conditional_marginals(s + 100, eligible, n), atol=1.0e-11
        )
        g, h = conditional_derivatives(s, member, eligible)
        np.testing.assert_allclose(g, q - member * eligible, atol=1.0e-11)
        for k in range(s.shape[1]):
            d = np.zeros_like(s)
            d[:, k] = 1.0e-5
            gp, _ = conditional_derivatives(s + d, member, eligible)
            gm, _ = conditional_derivatives(s - d, member, eligible)
            np.testing.assert_allclose((gp - gm)[:, k] / 2.0e-5, h[:, k], atol=1.0e-8)

    def test_exchange(self):
        incumbent = np.arange(8)[None]
        nominees = np.array([[8, 0, 1, 15, 11, 5, 7, 4, 25, 32]])
        free = outside(incumbent, nominees, 3)
        np.testing.assert_array_equal(free, [[8, 15, 11]])
        protect = incumbent == 7
        x = Exchanges(incumbent, free, protect, 4)
        z = np.array([[3, 3, 0, -2, 4, 5, 1.0]])
        y = x.exchange(z)
        np.testing.assert_array_equal(y, [[0, 1, 2, 3, 4, 15, 8, 7]])
        np.testing.assert_array_equal(
            x.exchange(z, maximum=1), [[0, 1, 2, 3, 4, 5, 15, 7]]
        )
        np.testing.assert_array_equal(x.exchange(z, cost=8), incumbent)
        np.testing.assert_array_equal(x.exchange(np.zeros_like(z)), incumbent)
        np.testing.assert_array_equal(
            Exchanges(incumbent, free, np.ones_like(incumbent, bool), 4).exchange(z),
            incumbent,
        )


if __name__ == "__main__":
    unittest.main()
