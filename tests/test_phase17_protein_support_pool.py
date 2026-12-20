import unittest

import numpy as np
from scipy.sparse import csr_matrix

from aigis.phase17.protein.conditional_library import DonorSurprise, panel_strata
from aigis.phase17.protein.support_pool import support_pool


class SupportTransfer(unittest.TestCase):
    def test_shortages(self):
        source = np.array([0, 1, 1])
        i = [0, 1, 1, 2, 2, 2, 2, 2, 2]
        j = [0, 0, 1, 0, 1, 2, 3, 4, 1]
        np.testing.assert_array_equal(panel_strata(3, 5, i, j, source), [0, 4, 5])
        with self.assertRaises(ValueError):
            panel_strata(4, 5, i, j, [0, 0, 1, 1])
        s = DonorSurprise(3, 5, i, j, [1] * len(i), source)
        self.assertTrue((s.excess(np.ones((2, 4, 3))) == 0.0).all())
        with self.assertRaises(ValueError):
            s.excess(np.ones((2, 4, 2)))

    def test_marginals(self):
        x = np.array([[6, 1, 0], [0, 2, 3]], "f")
        w = np.array([[0.5, 0.1, 0.2], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]], "f")
        np.testing.assert_allclose(support_pool(x, w, 0), x @ w.T)
        for a in [0.25, 1.0]:
            z = support_pool(csr_matrix(x), w, a)
            h = support_pool(x, csr_matrix(w), a, posterior=True)
            mass = w[0].sum()
            v = np.exp(a * x) * w[0]
            np.testing.assert_allclose(
                z[:, 0], mass * np.log(v.sum(1) / mass) / a, rtol=5.0e-6
            )
            np.testing.assert_allclose(
                h[:, 0], mass * (v * x).sum(1) / v.sum(1), rtol=5.0e-6
            )
            np.testing.assert_allclose(z[:, 1], x[:, 2])
            np.testing.assert_allclose(h[:, 1], x[:, 2])
            np.testing.assert_allclose(z[:, 2], 0.0)
            np.testing.assert_allclose(h[:, 2], 0.0)
