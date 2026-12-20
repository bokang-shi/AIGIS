"""Block search against a dense unlabelled reference and masked-panel checks."""

import unittest
from importlib.util import find_spec

if any(find_spec(dependency) is None for dependency in ["numpy", "scipy", "torch"]):
    raise unittest.SkipTest("Optional dependencies for the ligand suite are unavailable.")

import numpy as np

from aigis.phase17.ligands.geometry17 import retrieve


class Geometry(unittest.TestCase):
    def test_scan(self):
        rng = np.random.default_rng(121)
        x = rng.normal(size=(294, 22)).astype("f")
        x[7] = 0
        q = rng.normal(size=(11, 22)).astype("f")
        q[6] = 0
        mu = x.mean(0)
        sd = x.std(0)
        proj = rng.normal(size=(22, 9)).astype("f")
        support = rng.integers(1, 10, len(x))
        sample = retrieve(
            q,
            lambda rows: x[rows],
            mu,
            sd,
            proj,
            support,
            sequence=rng.permutation(len(x)),
            chunk=7,
            block=31,
        )
        norm = lambda a: a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1.0e-12)
        scale = lambda a: (
            norm((a - mu) / (sd + 0.055 * sd.mean() + 1.0e-6)) * (a != 0.0).any(1)[:, None]
        )
        y, u = scale(q), scale(x)
        sim = 0.44 * (y @ u.T) + 0.56 * (norm(y @ proj) @ norm(u @ proj).T)
        assert sample["valid"].sum() == 10 and not sample["valid"][6]
        for label, selector in [("all", support > 0), ("panel", support >= 5)]:
            selector[7] = False
            ordered = np.argsort(-np.where(selector, sim, -2.0), axis=1, kind="stable")[:, :24]
            ix = sample["valid"]
            np.testing.assert_array_equal(ordered[ix], sample[label + "_i"][ix])
            np.testing.assert_allclose(
                np.take_along_axis(sim, ordered, axis=1)[ix], sample[label][ix], atol=3.0e-7
            )

    def test_invalid(self):
        with self.assertRaises(ValueError):
            retrieve([], None, [0], [1], [0], [1, 1], sequence=[0, 0])


if __name__ == "__main__":
    unittest.main()
