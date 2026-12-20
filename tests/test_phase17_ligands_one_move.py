"""Generated-data checks for one move."""

import unittest
from importlib.util import find_spec

if any(find_spec(k) is None for k in ["numpy", "scipy"]):
    raise unittest.SkipTest("Optional numerical dependencies unavailable.")

from itertools import product

import numpy as np

from aigis.phase17.ligands.assay.one_move import align_pool, ap_change, choose, proposal


class Exchange(unittest.TestCase):
    def test_ap(self):
        p = np.array([[0.25, 1.0, 0.91, 0.0, 0.44]])
        order = np.array([[2, 4, 0]])
        change, count = ap_change(p, order)
        for row in range(order.shape[1]):
            for t in range(p.shape[1]):
                if t in order and t != order[0, row]:
                    continue
                option = order.copy()
                option[0, row] = t
                delta = 0.0
                for case in product((0, 1), repeat=p.shape[1]):
                    y = np.array(case)
                    weight = np.where(y, p[0], 1.0 - p[0]).prod()

                    def AP(a, y=y):
                        v = y[a[0]]
                        return (v * v.cumsum() / np.arange(1, len(v) + 1)).sum() / max(
                            y.sum(), 1
                        )

                    delta += weight * (AP(option) - AP(order))
                self.assertAlmostEqual(change[0, row, t], delta, places=10)
                self.assertAlmostEqual(count[0, row, t], p[0, t] - p[0, order[0, row]])

    def test_total(self):
        x = np.array([[0.2, 0.4, 0.7], [0.9, 0.99, 1.0]])
        z = align_pool(x, x[:, ::-1])
        np.testing.assert_allclose(z.sum(1), x.sum(1))
        self.assertTrue(np.all(np.diff(z, axis=1) < 0.0))

    def test_one_replacement(self):
        active = np.array([[0.1, 0.1, 0.1, 0.2, 0.2]])
        weak = np.array([[0.05, 0.2, 0.3, 0.2, 0.01]])
        prior = np.array([[0, 1, 2]])
        protect = np.array([[False, False, True, False, False]])
        delta = proposal(prior, protect, active, weak, 1.0, preserve=1)
        self.assertEqual((delta > 0).sum(), 1)
        q = choose(prior, delta, np.zeros_like(delta), 1.0)
        np.testing.assert_array_equal(q, [[0, 4, 2]])
        np.testing.assert_array_equal(
            choose(prior, delta, np.ones_like(delta), 0.1), prior
        )
