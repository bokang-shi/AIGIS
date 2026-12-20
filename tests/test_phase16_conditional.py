import unittest

import numpy as np
from aigis.phase16.conditional import conditional_transfer, covariance


class ConditionalTest(unittest.TestCase):
    def test_exact_solve_and_mask(self):
        rng = np.random.default_rng(1608)
        f = rng.normal(size=(14, 6))
        k = f @ f.T / 6.0
        labels = rng.normal(size=10)
        direct = k[10:, :10] @ np.linalg.solve(k[:10, :10] + 0.2 * np.eye(10), labels)
        for count in (0, 4, 10):
            part = conditional_transfer(k[:10, :10], k[10:, :10], labels, count)
            np.testing.assert_allclose(part.combine(), direct, atol=1.0e-10)
            np.testing.assert_allclose(part.combine(weight=0.0), part.masked)
            self.assertTrue(np.all(part.variance_removed >= 0.0))
            if count == 0:
                self.assertFalse(part.masked.any())
            if count == 10:
                self.assertFalse(part.residual.any())

    def test_disconnected_and_identical(self):
        same = np.ones((3, 3))
        separated = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 1.0]])
        k = covariance(same, same, separated, same)
        part = conditional_transfer(k[:2, :2], k[2:, :2], [0.1, 2.0], 1)
        np.testing.assert_allclose(part.residual, 0.0)
        np.testing.assert_allclose(part.variance_removed, 0.0)
        k = covariance(same, same, same, same)
        part = conditional_transfer(k[:2, :2], k[2:, :2], [0.1, 2.0], 1)
        self.assertGreater(part.residual[0], 0.0)
        self.assertGreater(part.variance_removed[0], 0.0)

    def test_reject_missing(self):
        with self.assertRaises(ValueError):
            conditional_transfer(np.eye(2), np.ones((1, 2)), [np.nan, 0.1], 1)


if __name__ == "__main__":
    unittest.main()
