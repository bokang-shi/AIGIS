import unittest

import numpy as np

from aigis.phase17.pairs.pair_risk import ranking_gram


class PairChecks(unittest.TestCase):
    def test_exact_matches(self):
        z = np.random.default_rng(937).normal(size=(34, 8))
        y = np.arange(len(z)) % 2
        g = np.repeat([0, 1, 2, 3], [9, 13, 11, 1])
        a = ranking_gram(z, y, g)
        brute = []
        for k in np.unique(g):
            pos, neg = z[(g == k) & (y == 1)], z[(g == k) & (y == 0)]
            if not len(pos) or not len(neg):
                continue
            s = (pos[:, None] - neg[None]).reshape(-1, z.shape[1])
            brute.append(s.T @ s / len(s))
        np.testing.assert_allclose(a, np.mean(brute, axis=0), atol=1.0e-13)


if __name__ == "__main__":
    unittest.main()
