"""Small synthetic example. No model downloads or biological records."""

import unittest

import numpy as np
from aigis.phase16.joint_response import (
    Ligands,
    chemical_kernel,
    directional_kernel,
    fit,
)


def example():
    rng = np.random.default_rng(8024)
    ligands = Ligands(
        rng.integers(0, 2, size=(10, 5, 96)),
        rng.normal(size=(10, 3, 40)),
        rng.normal(size=(10, 14)),
        rng.integers(0, 2, size=(10, 167)),
        rng.normal(size=(10, 192)),
        rng.normal(size=(10, 92)),
    )
    regions = [rng.normal(size=(7 + j, 24)) for j in range(6)]
    drug = np.array([0, 0, 1, 2, 3, 3, 4, 5, 5, 6, 7, 7])
    protein = np.array([0, 1, 2, 3, 0, 3, 2, 2, 1, 0, 2, 3])
    labels = np.array([0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 0, 1])
    return ligands, regions, drug, protein, labels


class TestJointResponse(unittest.TestCase):
    def test_reversing_one_chain(self):
        _, regions, *_ = example()
        before = directional_kernel(regions)
        after = directional_kernel([regions[0][::-1], *regions[1:]])
        np.testing.assert_allclose(before[0, 1:], -after[0, 1:], atol=1.0e-9)
        np.testing.assert_allclose(before.diagonal(), 1.0, atol=1.0e-9)
        self.assertGreater(np.linalg.eigvalsh(before).min(), -1.0e-9)

    def test_unknown_pair_and_batch_invariance(self):
        ligands, regions, drug, protein, labels = example()
        D = chemical_kernel(ligands, drug)
        P = directional_kernel(regions)
        source = np.unique(protein)
        model = fit(drug, protein, labels, D, P[np.ix_(source, source)], batch=3)
        self.assertAlmostEqual(float(model.beta.sum()), 0.0, places=8)
        new_d = np.array([8, 9, 9])
        new_t = np.array([4, 4, 5])
        x = chemical_kernel(ligands, drug, new_d)
        y = P[np.ix_(new_t, model.protein_ids)]
        scores = model.predict(x, y, batch=2)
        alone = model.predict(chemical_kernel(ligands, drug, [8]), y[:1])
        self.assertTrue(np.isfinite(scores).all())
        np.testing.assert_allclose(alone, scores[:1], atol=1.0e-9)
        # Unknown interactions are absent, even for source entities.
        self.assertEqual(len(model.beta), len(labels))

    def test_intercept_and_label_complement(self):
        ligands, regions, drug, protein, labels = example()
        D = chemical_kernel(ligands, drug)
        P = directional_kernel(regions[:4])
        a = fit(drug, protein, labels, D, P)
        b = fit(drug, protein, 1 - labels, D, P)
        np.testing.assert_allclose(a.beta, -b.beta, atol=1.0e-9)
        self.assertAlmostEqual(a.intercept, -b.intercept, places=8)


if __name__ == "__main__":
    unittest.main()
