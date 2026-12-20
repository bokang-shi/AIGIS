"""Development-only training contracts for the molecular and pair receivers."""

import unittest

import numpy as np
from aigis.phase16 import training as t
from scipy.sparse import csr_matrix


class FitTests(unittest.TestCase):
    def fixture(self):
        n = 54
        ids = np.broadcast_to(np.arange(32, dtype="i2"), (n, 32)).copy()
        z = {
            "ids": ids,
            "initial": np.zeros((n, 32), "f"),
            "leaderpos": ids,
            "priorpos": ids,
        }
        a = np.zeros((n, t.TARGETS), "f")
        a[0, [1, 4]] = 1
        a[1, 1] = 1
        b = np.zeros_like(a)
        b[0, 6] = 1
        b[1, 4] = 1
        return z, csr_matrix(a), csr_matrix(b)

    def test_only_assayed_contribute_to_preference(self):
        z, p, w = self.fixture()
        mask, y, weights, _, _ = t._receiver_rows("cond", z, p, w, 1)
        self.assertEqual(mask.sum(), 5)
        np.testing.assert_array_equal(y, [1, 1, 0, 1, 0])
        self.assertGreater(weights[-1], weights[0])
        self.assertAlmostEqual(float(weights.mean()), 1.0, 6)

    def test_measured_overlap_is_directional(self):
        z, p, w = self.fixture()
        q = np.arange(p.shape[0])
        g = (q[:, None] + 1 + np.arange(t.DEPTH)[None, :]) % len(q)
        g[1, 0] = 0
        x = t._pair_labels(z, q // 2, (g, None), p, w)
        m = x["conditional"].reshape(-1, t.DEPTH)
        self.assertEqual(m[0, 0], 1.0)
        self.assertEqual(m[1, 0], 0.5)
        self.assertEqual(m[2, 0], -1.0)
        self.assertAlmostEqual(x["risk"][0], 1.0 / 32)
        self.assertEqual(x["component"][0], 1.0)
        self.assertEqual(x["component"][1], 0.0)
        g[0, 0] = 0
        with self.assertRaises(ValueError):
            t._pair_labels(z, q, (g, None), p, w)

    def test_outcomes(self):
        z, p, w = self.fixture()
        a, b = t._outcomes(p, w, len(z["ids"]))
        self.assertEqual(a.nnz + b.nnz, 5)
        for x in (p + w, p * 2, p[:, :128]):
            with self.assertRaises(ValueError):
                t._outcomes(x, w, len(z["ids"]))

    def test_listwise_grouping(self):
        z, p, w = self.fixture()
        keep, y, weight, offset, g = t._receiver_rows("xe", z, p, w, 561)
        self.assertEqual(int(keep.sum()), 64)
        self.assertIsNone(weight)
        self.assertIsNone(offset)
        np.testing.assert_array_equal(g, [32, 32])
        self.assertEqual(y.sum(), 3.0)
