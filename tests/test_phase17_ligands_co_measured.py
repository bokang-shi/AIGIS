"""Generated-data checks for co measured."""

import unittest
from importlib.util import find_spec

if any(find_spec(k) is None for k in ["numpy", "scipy"]):
    raise unittest.SkipTest("Optional numerical dependencies unavailable.")

import numpy as np

from aigis.phase17.ligands.assay.co_measured import labels, multiplier, split


class Exposure(unittest.TestCase):
    def test_assignment(self):
        x = np.arange(15)
        pair = np.broadcast_to(np.array([4, 6, 8]), (15, 3))
        rec = np.array(
            [
                (0, 4, 1, 0, 0, 100.0),
                (0, 4, 1, 0, 0, 1.0),
                (1, 4, 1, 0, 0, 1.0),
                (1, 6, 1, 0, 0, 1.0e6),
                (2, 4, 5, 0, 0, 1.0),
                (2, 6, 5, 0, 1, 100.0),
                (3, 4, 5, 1, 0, 1.0),
                (3, 6, 5, 0, 0, 100.0),
                (4, 4, 9, 0, 0, 1.0),
                (4, 6, 10, 0, 0, 100.0),
            ],
            dtype=[
                ("parent", "i4"),
                ("target", "i4"),
                ("doc", "i4"),
                ("kind", "i4"),
                ("endpoint", "i4"),
                ("value", "f4"),
            ],
        )
        y = labels(x, pair, rec)
        self.assertEqual(y.sum(), 1)
        self.assertEqual(y[1], 1)
        rec["value"][:] = np.nan
        np.testing.assert_array_equal(y, labels(x, pair, rec))
        sc = x.copy()
        sc[1] = sc[2]
        groups = split(x, sc, rec)
        self.assertEqual(len(np.unique(groups[:4])), 1)
        self.assertEqual(len(np.unique(groups)), 4)
        s = multiplier(np.array([0.02, 0.7]), 0.1, np.ones(2), 1.0)
        self.assertLess(s["root"][0], s["root"][1])
        self.assertGreater(s["inverse"][0], s["inverse"][1])

    def test_features(self):
        from scipy.sparse import csr_matrix

        from aigis.phase17.ligands.assay.co_measured import (
            allocated_order,
            exposure_features,
        )

        target = np.array([[0, 2], [2, 1]])
        reference = csr_matrix([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0], [1.0, 1.0, 1.0]])
        seen = np.array([[0.9, 0.4], [0.8, 0.7]])
        design, b = exposure_features(
            target,
            reference,
            (seen, seen),
            seen,
            seen,
            seen > 1.0,
            seen,
            seen,
            seen,
            np.ones(len(target)),
        )
        self.assertEqual(design.shape, (2, 60))
        np.testing.assert_allclose(b, seen.sum(1))
        ids = allocated_order(
            target,
            seen,
            np.array([[0.0, 1.0], [0.0, 1.0]]),
            0.2,
            np.array([0.1, 0.9]),
            0.25,
        )
        np.testing.assert_array_equal(ids, np.array([[0, 2], [1, 2]]))
