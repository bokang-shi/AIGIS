import itertools
import unittest

import numpy as np
from aigis.phase16.profile_prefix import keep_first


class TestPrefix(unittest.TestCase):
    def test_exhaustive(self):
        rng = np.random.default_rng(8329)
        a = rng.uniform(size=(8, 6))
        b = rng.uniform(size=(8, 6, 6))
        b = b + b.transpose(0, 2, 1)
        b[:, np.arange(6), np.arange(6)] = 0.0
        selected, forecast = keep_first(a, b)
        self.assertTrue((selected[:, 0] == 0).all())
        for j in range(8):

            def score(order, j=j):
                seq = np.array(order)
                s = a[j, seq] + np.tril(b[j, seq[:, None], seq[None, :]], -1).sum(1)
                return float((s / np.arange(1, 7)).sum())

            val = max(score((0,) + x) for x in itertools.permutations(range(1, 6)))
            self.assertAlmostEqual(val, forecast[j], places=11)
            self.assertAlmostEqual(val, score(selected[j]), places=11)


if __name__ == "__main__":
    unittest.main()
