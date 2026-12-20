"""Synthetic tests for reference contrast and auxiliary pharmacology."""

import unittest

import numpy as np
from aigis.phase16.auxiliary_potency import fit, subset
from aigis.phase16.contrast_inference import Blend, train
from aigis.phase16.response_contrast import short_kernel
from scipy.special import softmax


class TestContrast(unittest.TestCase):
    def test_reference_subtraction(self):
        rng = np.random.default_rng(71)
        d = np.array([0, 0, 1, 1, 2, 2, 3, 4])
        p = np.array([0, 1, 1, 2, 0, 2, 1, 0])
        y = np.array([1, 0, 1, 0, 0, 1, 0, 1])
        x = rng.normal(size=(7, 8))
        gram = x @ x.T
        s = short_kernel([rng.normal(size=(53 + i, 12)) for i in range(5)])
        clusters = [0, 1, 1]
        fitted = train(gram[:5, :5], gram[:5, :5], s[:3, :3], d, p, y, clusters)
        query = gram[5:, :5]
        related = s[3:, :3]
        obs = np.array([[0.14, 0.33, 0.48], [0.54, 0.21, 0.40]])
        z = fitted.predict(np.ones(2), query, query, related, obs)
        # Explicit prediction at every source protein should match the
        # result computed using a single shifted query-to-protein kernel.
        for j in range(2):
            all_proteins = fitted.model.predict(np.tile(query[j], (3, 1)), s[:3, :3])
            x0 = fitted.model.predict(query[j : j + 1], related[j : j + 1])[0]
            weights = softmax(13 * related[j] - np.log([1, 2, 2]))
            self.assertAlmostEqual(z[j, 3], x0 - weights @ all_proteins)
            a = obs[j]
            local = softmax(1.6 * (a - a.mean()) / a.std(ddof=1) - np.log([1, 2, 2]))
            scale = 0.21 + np.sqrt(1 - related[j].max())
            self.assertAlmostEqual(z[j, 4], (x0 - local @ all_proteins) / scale)

    def test_external_prior(self):
        rng = np.random.default_rng(24)
        n = 27
        compound = {
            "bits": rng.integers(0, 256, size=(n, 5, 16), dtype="u1"),
            "maccs": rng.integers(0, 2, size=(n, 12)),
            "ac": rng.normal(size=(n, 30)),
            "atom": rng.normal(size=(n, 8)),
            "physical": rng.normal(size=(n, 14)),
        }
        rows = np.r_[np.arange(n), np.arange(0, n, 3)]
        endpoints = np.where(np.arange(len(rows)) % 2, "A", "B")
        y = rng.uniform(4.0, 8.0, size=len(rows))
        lhs = fit(compound, rows, endpoints, y, rank=8)
        rhs = fit(compound, rows, endpoints, y + (endpoints == "A"), rank=8)
        s = lhs.predict(compound)
        # Shifting all values on one endpoint by the same amount cancels.
        np.testing.assert_allclose(s, rhs.predict(compound), atol=1.0e-6)
        np.testing.assert_allclose(
            s[:3], lhs.predict(subset(compound, slice(3))), atol=1.0e-6
        )

    def test_optional_value_is_ligand_specific(self):
        rng = np.random.default_rng(403)
        x = rng.normal(size=(38, 6))
        model = Blend.fit(x)
        x[1, 5] = x[0, 5]
        anchor = model.predict(x)
        external = model.predict(x, use_prior=True)
        self.assertAlmostEqual(external[0] - external[1], anchor[0] - anchor[1])
        self.assertAlmostEqual(model.predict(x[1:2])[0], anchor[1])


if __name__ == "__main__":
    unittest.main()
