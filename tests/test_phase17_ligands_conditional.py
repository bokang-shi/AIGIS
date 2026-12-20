import os
import unittest
from importlib.util import find_spec

if any(find_spec(dependency) is None for dependency in ["numpy", "scipy"]):
    raise unittest.SkipTest("Optional dependencies for the ligand suite are unavailable.")

import numpy as np

from aigis.phase17.ligands.conditional17 import Interpolate, prevalence


class Check(unittest.TestCase):
    @unittest.skipUnless(
        os.environ.get("RESPONSE17_LIBRARY"),
        "Compile conditional17.cpp and define RESPONSE17_LIBRARY",
    )
    def test_exact(self):
        call = Interpolate(os.environ["RESPONSE17_LIBRARY"])
        rng = np.random.default_rng(52)
        u = rng.random((4, 21, 8))
        u /= np.linalg.norm(u, axis=-1, keepdims=True)
        g = (u @ u.transpose(0, 2, 1)).astype("f")
        y = rng.choice(3, (4, 20, 15), p=[0.65, 0.2, 0.15])
        y[:, :, 0] = 0
        a = y == 1
        w = y == 2
        prior = np.tile(prevalence(a.sum((0, 1)), w.sum((0, 1))), (4, 1))
        z = call(g, a, w, prior)
        self.assertTrue(np.all(z[:, 0] == 0))
        for i in range(len(g)):
            for j in range(1, y.shape[2]):
                obs = np.flatnonzero(y[i, :, j] > 0)
                v = a[i, obs, j] * 1.0
                f = prior[i, j]
                for b, (power, reg) in enumerate(((2, 0.12), (8, 0.08))):
                    K = g[i].astype("d") ** power
                    M = np.linalg.inv(K[np.ix_(obs + 1, obs + 1)] + np.eye(len(obs)) * reg)
                    q = K[0, obs + 1]
                    reference = [
                        q @ M @ v,
                        q @ M @ (1.0 - v),
                        q @ M @ q,
                        q @ M @ (v - f) / np.sqrt(1.0 + reg - q @ M @ q),
                        np.log1p(M.sum()),
                        ((M @ v).sum() + f) / (M.sum() + 1.0) - f,
                    ]
                    np.testing.assert_allclose(
                        z[i, j, b * 6 : b * 6 + 6], reference, atol=1.0e-6
                    )
        with self.assertRaises(ValueError):
            call(g, a, a, prior)


if __name__ == "__main__":
    unittest.main()
