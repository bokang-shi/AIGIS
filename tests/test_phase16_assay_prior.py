import unittest

import numpy as np
from aigis.phase16.assay_prior import offset


class TestOffset(unittest.TestCase):
    def test_signs(self):
        values = [[15, 8], [25, 60], [7, 46], [5.4, 3.0]]
        self.assertGreater(offset(*values), 0.0)
        self.assertAlmostEqual(offset(*values), -offset(*[y[::-1] for y in values]))
        self.assertEqual(offset(*([[3, 3]] * 4)), 0.0)
        self.assertLess(offset(*values[:3], [1000.0, 500.0]), offset(*values))
        trial = offset(*[np.tile(y, (7, 1)) for y in values])
        np.testing.assert_allclose(trial, offset(*values))
        self.assertLess(np.abs(trial).max(), 4.0 / 24.0)

    def test_error(self):
        for bad in ([-0.1, 0], [0, np.nan], [1, 2, 3], []):
            with self.assertRaises(ValueError):
                offset(*([bad] * 4))


if __name__ == "__main__":
    unittest.main()
