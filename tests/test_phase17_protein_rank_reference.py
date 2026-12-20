"""Small deterministic tests requiring only NumPy. Can be run without PyTorch."""

import math
import unittest

import numpy as np

from aigis.phase17.protein.rank_reference import NearestReference


class ReferenceTest(unittest.TestCase):
    def test_conservative_tie_and_repetition(self):
        # The two classes on the same reference reduce to a single active.
        s = NearestReference(5, 2, [0, 0, 4], [0, 0, 0], [0, 1, 0])
        x = np.array([5.0, 1.0, 5.0, 2.0, 0.0])
        out = s.score_one(x)
        self.assertEqual(out.shape, (3, 2))
        self.assertAlmostEqual(out[0, 0], -math.log(1.0 - 3 / 10))
        self.assertAlmostEqual(out[1, 0], -math.log(2 / 5))
        self.assertEqual(out[2, 0], 0.0)
        self.assertTrue((out[:, 1] == 0.0).all())
        np.testing.assert_allclose(s.score(y for y in [x, x]), [out, out])
        with self.assertRaises(ValueError):
            s.score_one(np.full(len(x), np.nan))

    def test_frequency_matched_strata(self):
        # One active in each of two three-ligand sources. At the active
        # threshold there is one ligand closer/tied in each source.
        x = np.array([8.0, 3.0, 5.0, 9.0, 2.0, 4.0])
        s = NearestReference(
            6, 1, [0, 4], [0, 0], [1, 1], stratum=[5, 5, 5, 12, 12, 12]
        )
        np.testing.assert_allclose(s.score_one(x)[:, 0], [-math.log(5 / 9)] * 2 + [0.0])
        with self.assertRaises(ValueError):
            NearestReference(6, 1, [5], [1], [1])
