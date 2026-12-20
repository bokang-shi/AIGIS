"""Withhold both recipient and validation rows when teaching replacements."""

import unittest
from importlib.util import find_spec

import numpy as np


@unittest.skipUnless(find_spec("scipy"), "Needs sparse matrices")
class CalibrationTests(unittest.TestCase):
    def test_donors(self):
        from scipy.sparse import csr_matrix

        from research.phase17.competition import training_votes

        fold = np.repeat(np.arange(4), 16)
        neighbours = np.tile(np.arange(16, 64), (64, 1))
        scores = np.broadcast_to(np.linspace(1.0, 0.25, 48), neighbours.shape)
        activity = csr_matrix(np.eye(4)[fold])
        q = np.array([0, 3])
        ids = np.tile(np.arange(4), (2, 1))
        y, n = training_votes(
            q, ids, 1, fold, (neighbours, scores), activity, activity * 0
        )
        self.assertFalse(n.any())
        self.assertFalse(y[:, :2].any())
        self.assertTrue((y[:, 2] > y[:, 3]).all())
        self.assertTrue((y[:, 3] > 0).all())
        neighbours[3, -1] = 2
        with self.assertRaisesRegex(ValueError, "donor fold"):
            training_votes(q, ids, 1, fold, (neighbours, scores), activity, activity)

    def test_excluded_recipient(self):
        from research.phase17.competition import prepare

        with self.assertRaisesRegex(ValueError, "outer test"):
            prepare(None, np.array([1]), np.arange(4), 1, None, None, None, None)
