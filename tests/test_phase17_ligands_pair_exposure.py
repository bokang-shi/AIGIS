"""Generated-data checks for pair exposure."""

import unittest
from importlib.util import find_spec

if any(find_spec(k) is None for k in ["numpy"]):
    raise unittest.SkipTest("Optional numerical dependencies unavailable.")

import numpy as np

from aigis.phase17.ligands.assay.co_measured import labels
from aigis.phase17.ligands.assay.pair_exposure import (
    exposure_weights,
    features,
    jointly_observed,
    orientation,
)


class Allocation(unittest.TestCase):
    def test_matching(self):
        parent = np.array([19, 11, -1, 35])
        t = np.array([[2, 3, 4, 5], [2, 4, 8, 3], [3, 2, 4, 9], [1, 2, 3, 4]])
        e = np.array(
            [
                (11, 2, 120, 1, 0, 37),
                (11, 4, 120, 1, 0, 7),
                (11, 4, 120, 1, 0, 81),
                (11, 8, 120, 1, 1, 110),
                (11, 3, 120, 2, 0, 8),
                (19, 2, 40, 0, 0, 15),
                (19, 3, 39, 0, 0, 18),
                (35, 1, 2, 0, 0, 6),
                (35, 3, 2, 0, 0, 75),
                (35, 4, 2, 0, 0, 15),
                (35, 2, 3, 0, 0, 33),
            ],
            dtype=[
                (k, "i8") for k in ("parent", "target", "doc", "kind", "endpoint", "nM")
            ],
        )
        flag = jointly_observed(parent, t, e)
        self.assertFalse(flag[[0, 2]].any())
        self.assertEqual(np.flatnonzero(flag[1]).tolist(), [0])
        self.assertEqual(np.flatnonzero(flag[3]).tolist(), [1, 2, 5])
        np.testing.assert_array_equal(flag.any(1), labels(parent, t, e))
        e["nM"] = 99999
        np.testing.assert_array_equal(flag, jointly_observed(parent, t, e[::-1]))

    def test_pair_symmetry(self):
        rng = np.random.default_rng(9123)
        n, k = 12, 8
        x = rng.random((n, k, 4))
        ctx = rng.random((n, 3))
        aux = np.ones((n, k * (k - 1) // 2, 1))
        a = features(x, ctx, aux)
        x[:, 0, :], x[:, 1, :] = x[:, 1, :].copy(), x[:, 0, :].copy()
        np.testing.assert_array_equal(a[:, 0], features(x, ctx, aux)[:, 0])
        s = rng.random((n, k))
        o = rng.random((n, k))
        c = rng.random((n, k))
        proba = rng.random(aux.shape[:2])
        p = rng.random(n)
        w, y = exposure_weights(proba, p, 0.4, k)
        np.testing.assert_allclose(w.sum((1, 2)), k * (k - 1))
        z = orientation(s, o, c, w, y)
        np.testing.assert_allclose(z, -z.transpose(0, 2, 1))
        np.testing.assert_allclose(
            z, orientation(s + 3.0, o + 5.0, c, w, y), atol=1.0e-9
        )
        self.assertTrue(np.all(np.abs(z).sum((1, 2)) <= y))
        with self.assertRaises(ValueError):
            orientation(s, o, c, w + np.triu(w, 1), y)
