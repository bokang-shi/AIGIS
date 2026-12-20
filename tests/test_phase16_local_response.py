import unittest

import numpy as np
from aigis.phase16.local_response import contrastive_response


class TestLocalCorrection(unittest.TestCase):
    def test_sign(self):
        v = [np.array([v, 0.0]) for v in (0.2, -0.3, 0.1, 0.6)]
        extra = {
            "mixed_log": [3.0, 1.0],
            "activity_odds": [-0.4, 0.0],
            "local_odds": [0.8, 0.0],
            "broad_count": [0.3, 0.0],
            "local_broad": [0.2, 0.0],
        }
        for mode in ("ordinary", "balanced"):
            pred = contrastive_response(*v, mode=mode, **extra)
            self.assertEqual(pred[1], 0.0)
            rev = {
                n: (w if n == "mixed_log" else -np.array(w)) for n, w in extra.items()
            }
            np.testing.assert_allclose(
                pred, -contrastive_response(*[-w for w in v], mode=mode, **rev)
            )
            single = contrastive_response(
                *[w[0] for w in v], mode=mode, **{n: w[0] for n, w in extra.items()}
            )
            self.assertAlmostEqual(single, pred[0])

    def test_equal(self):
        terms = {
            "mixed_log": 1.0,
            "activity_odds": 0.0,
            "local_odds": 0.0,
            "broad_count": 0.0,
            "local_broad": 0.0,
        }
        self.assertEqual(contrastive_response(0.5, 1.0, 0.5, 0.5, **terms), 0.625)
        with self.assertRaises(ValueError):
            contrastive_response(np.nan, 1.0, 0.5, 0.5, **terms)


if __name__ == "__main__":
    unittest.main()
