import unittest

import numpy as np
from aigis.phase16.class_transfer import pool


class TestPooling(unittest.TestCase):
    def test_preserves_order_and_independence(self):
        x = np.array([[0.6, 0.3, 0.9, 0.2, 0.4], [0.1, -0.1, 0.5, 0, 1.0]])
        labels = [0, 1, 0, 1, 2]
        for rule in ("half", "count"):
            z = pool(x, labels, rule)
            np.testing.assert_allclose(z[0], pool(x[0], labels, rule))
            np.testing.assert_array_equal(z[:, -1], x[:, -1])
            np.testing.assert_allclose(z[:, [0, 2]].mean(1), x[:, [0, 2]].mean(1))
            self.assertTrue((z[:, 2] > z[:, 0]).all())
        np.testing.assert_allclose(
            pool(x, labels)[0], [0.675, 0.275, 0.825, 0.225, 0.4]
        )

    def test_shape(self):
        with self.assertRaises(ValueError):
            pool([1, 2], [0])
        with self.assertRaises(ValueError):
            pool([1, np.nan], [1, 1])


if __name__ == "__main__":
    unittest.main()
