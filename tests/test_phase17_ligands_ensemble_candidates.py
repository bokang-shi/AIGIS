"""Generated-data checks for ensemble candidates."""

import unittest
from importlib.util import find_spec

if any(find_spec(k) is None for k in ["numpy"]):
    raise unittest.SkipTest("Optional numerical dependencies unavailable.")

import numpy as np

from aigis.phase17.ligands.ensemble_candidates import pooled, shortlist


class Nomination(unittest.TestCase):
    def test_reference_censor(self):
        rng = np.random.default_rng(1514)
        n, p, k = 29, 37, 11
        total = np.zeros((n, p))
        heads = []
        for _ in range(4):
            x = rng.normal(size=(n, p))
            j = np.argsort(-x, axis=1)[:, :19]
            a = np.take_along_axis(x, j, axis=1)
            total += np.maximum(x - a[:, [-1]], 0.0)
            heads.append((j, a))
        ids, out = shortlist(heads, k, p, batch=3)
        np.testing.assert_array_equal(ids, np.argsort(-total, axis=1)[:, :k])
        z = total[np.arange(n)[:, None], ids]
        np.testing.assert_allclose(
            out["gap_mean"] - out["gap_mean"][:, [0]],
            (z - z[:, [0]]) / 4.0,
            atol=5.0e-7,
        )
        np.testing.assert_array_equal(
            np.argsort(-pooled(out, z), axis=1),
            np.broadcast_to(np.arange(k), ids.shape),
        )
        duplicate = heads[0][0].copy()
        duplicate[:, 0] = duplicate[:, 1]
        with self.assertRaises(ValueError):
            shortlist([(duplicate, heads[0][1])], k, p)
        ids, _ = shortlist(
            [(np.arange(9, -1, -1)[None], np.array([[3.0] * 9 + [2.0]]))], 5, 10
        )
        np.testing.assert_array_equal(ids, [[1, 2, 3, 4, 5]])
