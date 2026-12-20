import unittest

import numpy as np

from aigis.phase17.protein.rank_reference import NearestReference
from aigis.phase17.protein.stream_reference import RankAccumulator, bins


class StreamingNullTest(unittest.TestCase):
    def test_ties_negatives_and_empty_columns(self):
        rng = np.random.default_rng(3201)
        x = rng.normal(size=(4, 107)).round(2).astype(np.float16)
        x[:, 9:13] = -0.3
        x[0, :] = -0.0
        x[:, -1] = 0.0
        x[1, 0] = 1.0e-7
        i = rng.integers(0, x.shape[1], 206)
        t = rng.integers(0, 13, len(i))
        y = rng.integers(0, 2, len(i))
        for source in (None, rng.integers(0, 5, x.shape[1])):
            bank = NearestReference(x.shape[1], 17, i, t, y, source)
            ref = bank.score(x)
            for step in [1, 3, 61, 107]:
                acc = RankAccumulator(bank, len(x))
                for j in range(0, x.shape[1], step):
                    acc.add(x[:, j : j + step])
                np.testing.assert_allclose(ref, acc.finish(), rtol=0.0, atol=1.0e-13)
                with self.assertRaises(ValueError):
                    acc.finish()
            with self.assertRaises(ValueError):
                RankAccumulator(bank, 1).finish()
        self.assertEqual(bins(np.array([-0.0, 0.0])).tolist(), [32768, 32768])
        with self.assertRaises(ValueError):
            bins(np.array([np.nan]))
