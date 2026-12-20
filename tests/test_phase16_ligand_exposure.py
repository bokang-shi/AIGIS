import unittest

import numpy as np
from aigis.phase16 import ligand_exposure as ex


class TestExposure(unittest.TestCase):
    def test_gap_and_support(self):
        a, b = ex.alignment([list("AIL-X")], [list("AV--X"), list("AILFX")])
        np.testing.assert_allclose(a, [[1 / 3, 0.75]])
        np.testing.assert_allclose(b, [[2 / 3, 0.75]])
        z = np.zeros_like(a)
        w = ex.donor_weights(z, z, z, z, a, b, [1000, 1], limit=1)
        np.testing.assert_array_equal(w, [[0, 1]])
        self.assertGreater(ex.donor_weights(*([z] * 6), [10, 20])[0, 1], 0.5)

    def test_calibrate_one_query(self):
        x = np.array([[1.0, 0.25], [0.12, 0.8], [0.30, 1.0]])
        c = ex.ligand_kernel(x, "mix")
        k = ex.ligand_kernel(x, "mix", c, reference=True)
        np.testing.assert_allclose(k.mean(0), 1.0, atol=1.0e-6)
        np.testing.assert_allclose(ex.ligand_kernel(x[1:2], "mix", c), k[1:2])
        w = ex.record_weights([2, 3], [1, 1])
        np.testing.assert_allclose(w.mean(), 1.0)
        self.assertGreater(w[0], w[1])

    def test_transport(self):
        layout = np.array([[1.0, 0], [0, 1.0], [0, 0], [0, 0]])
        y = ex.ligand_density([[2.0, 3.0]], layout, [1, 1, 0, 0])
        np.testing.assert_allclose(y[0, 0], np.log([2.5 / 1.5, 3.5 / 1.5]), atol=1.0e-6)
        np.testing.assert_array_equal(y[0, 1], [0.0, 0.0])
        w = np.array([[0.5, 0.5]])
        z = ex.project(y, w)
        self.assertAlmostEqual(float(z[0, 0, 0]), float(y[0, 0].mean() * 0.8), places=6)
        gate = ex.project(y, w, beta=1.0)
        self.assertAlmostEqual(
            float(gate[0, 0, 0]), float(np.log(np.exp(0.8 * y[0, 0]).mean())), places=6
        )
        with self.assertRaises(ValueError):
            ex.project(y, w * 2)


if __name__ == "__main__":
    unittest.main()
