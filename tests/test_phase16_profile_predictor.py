import unittest

import numpy as np
from aigis.phase16.profile_predictor import Pair, Residual, Slate, rank_profiles
from scipy.special import expit, log_softmax, logit


class PredictorTest(unittest.TestCase):
    def test_anchors(self):
        rng = np.random.default_rng(2447)
        ids = np.tile(np.arange(64, dtype="i4"), (4, 1))
        slate = Slate(ids, rng.normal(size=ids.shape), rng.normal(size=ids.shape))
        dense = np.full(128, 500)
        dense[:5] = 18
        states = rng.normal(size=(4, 64, 8))
        w = log_softmax(rng.normal(size=(4, 8)), axis=1)
        raw = logit((expit(states) * np.exp(w)[:, None, :]).sum(2))
        pair = Pair(raw, rng.normal(size=ids.shape))
        previous = ids[:, :10]
        cases = [
            (slate, None),
            (
                Slate(
                    np.where(ids >= 32, ids + 64, ids), slate.admission, slate.display
                ),
                Residual(slate, pair),
            ),
        ]
        for source, extra in cases:
            d = rank_profiles(
                source, previous, dense, ids, pair, states, w, residual=extra
            )
            self.assertTrue(np.all((d["alpha"] >= 0.0) & (d["alpha"] <= 1.0)))
            np.testing.assert_array_equal(
                np.sort(d["order"], axis=1), np.sort(d["independent_order"], axis=1)
            )
            for row in d["order"]:
                self.assertTrue(set(range(5)).issubset(set(row)))
                self.assertEqual(10, len(set(row)))
        dense[:10] = 12
        d = rank_profiles(slate, previous, dense, ids, pair, states, w)
        np.testing.assert_array_equal(np.sort(d["order"], axis=1), previous)


if __name__ == "__main__":
    unittest.main()
