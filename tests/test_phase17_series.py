"""Invariance checks on synthetic batches and an analytic transport example."""

import unittest

import numpy as np
from scipy.sparse import csr_matrix

from aigis.phase17.cohort import discrepancy, operators, sparse_fields


class SeriesTests(unittest.TestCase):
    def test_submission_boundaries_and_identical_fingerprints(self):
        rnd = np.random.default_rng(8)
        x = rnd.integers(0, 256, (9, 5, 256), dtype=np.uint8)
        x[2] = x[0]
        a = {
            "packed": x,
            "hidden": rnd.normal(size=(9, 4, 16)).astype("f"),
            "graph": rnd.normal(size=(9, 24)),
            "language": rnd.normal(size=(9, 40)),
        }
        g = np.array([0, 0, 0, 0, 1, 1, 1, 1, 2])
        bank = np.zeros(9, dtype=int)
        u, v, w = operators(g, bank, a, [(0.0, 0.0, 1.0)])
        for m in [u, v]:
            q, j = m.nonzero()
            self.assertTrue((g[q] == g[j]).all())
            self.assertFalse((q == j).any())
            self.assertFalse(m[0, 2] or m[2, 0])
        self.assertEqual(w[-1], 0.0)
        bank[2] = 1
        with self.assertRaises(ValueError):
            operators(g, bank, a, [(0.0, 0.0, 1.0)] * 2)

    def test_no_drift_or_singleton(self):
        p = np.array([[0, 1, -1], [0, 1, -1], [0, 1, -1], [1, 0, -1]])
        m = sparse_fields(p, np.eye(4, 3), 3)
        a = csr_matrix(([1.0, 1.0], ([0, 1], [1, 2])), shape=(4, 4))
        b = csr_matrix(([1.0, 1.0], ([0, 1], [2, 0])), shape=(4, 4))
        out = discrepancy(p, a, b, m, m, *[np.ones(4)] * 4)
        self.assertFalse(out.any())
        c = sparse_fields(p, np.zeros_like(p), 3)
        delta = discrepancy(p, a, b, m, c, *[np.ones(4)] * 4, chunk=2)
        np.testing.assert_allclose(
            delta[:2], [[0.0, np.log(46), 0.0], [-np.log(46), 0.0, 0.0]]
        )
        self.assertFalse(delta[2:].any())
        with self.assertRaises(ValueError):
            sparse_fields(np.array([[0, 0]]), np.array([[0.3, 0.4]]), 2)
