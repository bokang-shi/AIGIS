import unittest

import numpy as np
from aigis.phase16.profile_neighbourhood import Regimes


class TestRegimes(unittest.TestCase):
    def test_tied_and_distinct(self):
        a = np.full((12, 144), 0.8)
        b = np.full((12, 144), 0.4)
        reg = Regimes.fit([a, b, b])
        p = reg.weights(b)
        self.assertLess(p.max(), 0.501)
        np.testing.assert_allclose(p.sum(1), 1.0)
        np.testing.assert_allclose(p[:, 1], p[:, 2])
        pred = np.ones((12, 3, 8)) * 0.3
        pred[:, 0] = 0.7
        np.testing.assert_allclose(reg.mix(a, pred), 0.7)
        np.testing.assert_allclose(reg.mix(b, pred), 0.3)
        with self.assertRaises(ValueError):
            reg.mix(a, pred[:5])


if __name__ == "__main__":
    unittest.main()
