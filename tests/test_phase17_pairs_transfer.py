"""Reference and native implementation agreement using synthetic data."""

import os
import unittest

import numpy as np

from aigis.phase17.pairs.transfer import pair_moments


class TestMoments(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(712)
        self.x = rng.normal(size=(7, 12, 4)).astype("f")
        self.z = rng.normal(size=(7, 17, 4)).astype("f")
        self.a = np.r_[np.arange(12), rng.integers(0, 12, size=83)]
        self.b = np.r_[np.arange(17), rng.integers(0, 17, size=78)]
        self.y = rng.integers(0, 2, size=95)

    def test_column_renumbering(self):
        f = pair_moments(self.x, self.z, self.a, self.b, self.y)
        g = pair_moments(
            self.x[:, ::-1], self.z[:, ::-1], 11 - self.a, 16 - self.b, self.y, batch=1
        )
        np.testing.assert_allclose(f, g)
        with self.assertRaises(ValueError):
            pair_moments(self.x, self.z, self.a + 1, self.b, self.y)
        with self.assertRaises(ValueError):
            pair_moments(self.x, self.z, self.a, np.zeros_like(self.b), self.y)

    @unittest.skipUnless(
        os.getenv("JOINT_MOMENTS_LIB"), "Optional C++ routine unavailable"
    )
    def test_native_agreement(self):
        f = pair_moments(self.x, self.z, self.a, self.b, self.y)
        g = pair_moments(
            self.x,
            self.z,
            self.a,
            self.b,
            self.y,
            native=os.environ["JOINT_MOMENTS_LIB"],
            batch=3,
        )
        np.testing.assert_allclose(f, g, rtol=3.0e-6)


if __name__ == "__main__":
    unittest.main()
