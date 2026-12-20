"""Exact conditional cardinality and sparse-anchor expectations."""

import itertools
import unittest
from importlib.util import find_spec

if any(find_spec(dependency) is None for dependency in ["numpy", "scipy"]):
    raise unittest.SkipTest("Optional dependencies for the ligand suite are unavailable.")

import numpy as np
from scipy.special import expit, softmax

from aigis.phase17.ligands.panel17 import aggregate, conditional_size, predict


class Gates(unittest.TestCase):
    def test_posterior(self):
        rng = np.random.default_rng(91)
        z = rng.normal(size=(5, 7, 4))
        pi = rng.normal(size=(5, 4))
        px, pc, pg = conditional_size(z, pi, 4)
        p = expit(z)
        m = softmax(pi, axis=-1)
        seen = np.zeros_like(px)
        both = seen.copy()
        g = np.zeros(len(px))
        for code in itertools.product((0, 1), repeat=7):
            bits = np.asarray(code)
            mass = (np.where(bits[None, :, None], p, 1.0 - p).prod(1) * m).sum(-1)
            seen += mass[:, None] * bits[None, :]
            if bits.sum() >= 4:
                both += mass[:, None] * bits[None, :]
                g += mass
        np.testing.assert_allclose(px, seen, atol=1.0e-13)
        np.testing.assert_allclose(pc, both / seen, atol=1.0e-13)
        np.testing.assert_allclose(pg, g, atol=1.0e-13)

    def test_shrink(self):
        x = np.arange(20)[None, :]
        a = np.arange(20)[::-1].copy()[None, :]
        raw = {key: a.astype(float) for key in ("count", "gain", "plainrank")}
        posterior = expit(2.0 * x - 20)
        ids, _, _, anchors = predict(x, np.ones(20), raw, posterior, np.ones_like(x))
        np.testing.assert_array_equal(np.sort(ids), x[:, :10])
        self.assertEqual(anchors.sum(), 10)

    def test_mixture(self):
        values = [
            {
                "probability": np.array([[0.1, 0.8]]),
                "alpha": np.array([[1.0, 0.0]]),
                "query": np.array([[0.5]]),
            },
            {
                "probability": np.array([[0.9, 0.2]]),
                "alpha": np.array([[0.0, 1.0]]),
                "query": np.array([[0.3]]),
            },
        ]
        p, a, q = aggregate(values)
        np.testing.assert_allclose(p, [[0.5, 0.5]])
        np.testing.assert_allclose(a, [[0.1, 0.2]])
        np.testing.assert_allclose(q, [[0.4]])


if __name__ == "__main__":
    unittest.main()
