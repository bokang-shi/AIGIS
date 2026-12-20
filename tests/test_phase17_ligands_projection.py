"""Compare Schur exclusion against a direct solve on every complementary set."""

import os
import unittest
from importlib.util import find_spec

if any(find_spec(dependency) is None for dependency in ["numpy", "scipy"]):
    raise unittest.SkipTest("Optional dependencies for the ligand suite are unavailable.")

import numpy as np

from aigis.phase17.ligands.projection17 import Projection
from aigis.phase17.ligands.support17 import POWERS, RIDGE


class BlockTest(unittest.TestCase):
    @unittest.skipUnless(
        os.getenv("PROJECTION17_LIBRARY"),
        "Compile projection17.cpp and set PROJECTION17_LIBRARY",
    )
    def test_inverse(self):
        proj = Projection(os.environ["PROJECTION17_LIBRARY"])
        rng = np.random.default_rng(3)
        v = rng.random((4, 26, 13), dtype=np.float32)
        v /= np.linalg.norm(v, axis=-1, keepdims=True)
        g = v @ v.transpose(0, 2, 1)
        mask = rng.random((4, 25, 12)) < 0.23
        mask[:, :, 0] = True
        mask[:, :, 1] = False
        valid = rng.random((4, 25)) < 0.72
        out = proj(g, mask, valid)
        self.assertTrue(np.all(out[:, :, 2::8] >= -1.0e-5))
        for i in range(4):
            for loc, (p, reg) in enumerate(zip(POWERS, RIDGE)):
                gram = g[i] ** p

                def cover(take, i=i, gram=gram, reg=reg):
                    ix = np.flatnonzero(take & valid[i]) + 1
                    A = gram[np.ix_(ix, ix)] + reg * np.eye(len(ix))
                    v = gram[0, ix]
                    return v @ np.linalg.solve(A, v)

                full = cover(valid[i])
                for j, inds in enumerate(mask[i].T):
                    direct = cover(inds)
                    self.assertAlmostEqual(out[i, j, 8 * loc], direct, places=5)
                    self.assertAlmostEqual(
                        out[i, j, 8 * loc + 1], full - cover(~inds), places=5
                    )


if __name__ == "__main__":
    unittest.main()
