"""Data-free checks for the direct molecular response components."""

import unittest
from importlib.util import find_spec

if any(find_spec(name) is None for name in ("numpy", "scipy")):
    raise unittest.SkipTest("NumPy and SciPy are required for response tests.")
import numpy as np

from aigis.phase17.ligands.assay.local_preference import LocalResponses, potential
from aigis.phase17.ligands.assay.matched_endpoints import classes, pairs


class TestResponse(unittest.TestCase):
    def test_bounds(self):
        self.assertEqual(
            classes(
                np.array([10, 1000, 1000, 1100, 10000, 10000, 20000]),
                np.array([3, 0, 2, 1, 3, 4, 2]),
            ).tolist(),
            [0, 1, 1, 0, -1, -1, 0],
        )

    def test_labels(self):
        item = np.array(
            [
                (2, 1, 2, 0, 1, 0, 30.0),
                (2, 3, 2, 0, 1, 3, 14200.0),
                (2, 4, 1, 0, 1, 4, 18500.0),
                (2, 5, 2, 0, 1, 4, 20000.0),
                (2, 5, 2, 0, 1, 0, 100.0),
            ],
            dtype=[
                ("parent", "i4"),
                ("target", "i4"),
                ("doc", "i4"),
                ("kind", "i4"),
                ("endpoint", "i4"),
                ("relation", "i4"),
                ("nM", "f8"),
            ],
        )
        z = pairs(item)
        self.assertEqual((len(z), z["active"][0], z["weak"][0]), (1, 1, 3))
        self.assertEqual(len(pairs(item, same_document=False)), 2)

    def test_matching(self):
        d = np.array(
            [
                [1, 1, 1, 0, 1, 1],
                [1, 2, 2, 0, 1, -1],
                [2, 1, 2, 0, 1, -1],
                [2, 2, 2, 0, 1, 1],
                [3, 1, 2, 0, 1, 1],
                [3, 2, 2, 0, 1, -1],
                [3, 3, 2, 0, 1, -1],
            ],
            int,
        )
        data = dict(zip(("donor", "target", "doc", "kind", "endpoint", "label"), d.T))
        score = LocalResponses(data, 6, 5)
        ind = np.array([[1, 2, 3], [1, 2, 0], [0, 4, 5]])
        sel = np.array([[2, 1, 3], [2, 3, 1], [0, 1, 2]])
        sim = np.array([[0.7, 0.7, 0.55], [0.7, 0.7, 0.55], [0.99, 0.8, 0.4]])
        _a, w, v, count = score.collect(ind, sim, sel)
        self.assertAlmostEqual(v[0, 0, 1], 1.0)
        self.assertAlmostEqual(v[1].sum(), 1.0)
        self.assertAlmostEqual(v[0].sum(), 1 + np.exp(-2.4) * np.sqrt(2.0))
        self.assertAlmostEqual(count[0].sum(), 1 + np.sqrt(2.0))
        self.assertAlmostEqual(w[0, 0], 1.0 + np.exp(-2.4))
        result = score.scores(ind, sim, sel)
        self.assertGreater(result["opposite"][0, 0], 0.0)
        self.assertGreater(result["direct"][0, 0], result["direct"][0, 1])
        self.assertAlmostEqual(result["opposite"][1, 0], 0.0)
        for key in result:
            self.assertAlmostEqual(np.abs(result[key][-1]).sum(), 0.0)
        null = score.scores(ind, sim, np.zeros((3, 1), int))
        self.assertTrue(all(np.all(x == 0) for x in null.values()))

    def test_potential(self):
        vote = np.array([[[0, 3, 0], [1, 0, 0], [0, 0, 0]]], float)
        u = potential(vote)
        self.assertGreater(u[0, 0], 0.0)
        self.assertAlmostEqual(u[0, 2], 0.0)
        self.assertAlmostEqual(u[0].sum(), 0.0)
        self.assertAlmostEqual(
            3 - 4 / (1 + np.exp(-2.0 * u[0, 0])) - 0.25 * u[0, 0], 0.0, places=6
        )
        np.testing.assert_allclose(u, -potential(vote.transpose(0, 2, 1)), atol=1.0e-10)


if __name__ == "__main__":
    unittest.main()
