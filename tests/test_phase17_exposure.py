"""Hand-evaluated tests for the response-independent coverage score."""

import importlib.util
import unittest

if any(importlib.util.find_spec(v) is None for v in ("scipy", "numpy")):
    raise unittest.SkipTest("NumPy and SciPy are required for sequence transfer")

import numpy as np

from aigis.phase17.curvature.exposure import aligned_identity, sequence_coverage


class ExposureTest(unittest.TestCase):
    def test_alignment(self):
        z = aligned_identity([list("AT-A"), list("A.AA"), list("GTT-")])
        np.testing.assert_allclose(
            z, [[1.0, 2 / 3, 1 / 3], [2 / 3, 1.0, 0.0], [1 / 3, 0.0, 1.0]]
        )
        with self.assertRaises(ValueError):
            aligned_identity([list("A-"), list("-.")])

    def test_ligand_conditioning(self):
        d = [0, 0, 1, 1]
        t = [1, 2, 1, 1]
        chem = np.array([[1.0, 0.1], [0.1, 1.0]])
        prot = np.array([[0.0, 0.2, 0.8], [0.0, 0.6, 0.4]])
        full = sequence_coverage(
            d, t, chem, prot, degree=0, power=1, temperature=1, nearest=None
        )
        np.testing.assert_allclose(np.exp(full.marginal), [1.2 / 3, 1.6 / 3])
        f = np.exp(-0.9)
        np.testing.assert_allclose(
            np.exp(full.conditional),
            [(1.0 + 0.2 * f) / (2 + f), (f + 0.6) / (2 * f + 1)],
        )
        np.testing.assert_allclose(full.enrichment, full.conditional - full.marginal)
        local = sequence_coverage(d, t, chem, prot, power=1, nearest=1)
        np.testing.assert_allclose(np.exp(local.conditional), [0.2, 0.6])
        # One query can be processed independently.
        q = sequence_coverage(d, t, chem[1:], prot[1:], power=1, nearest=1, batch=1)
        np.testing.assert_allclose(q.conditional, local.conditional[1:])
        with self.assertRaises(ValueError):
            sequence_coverage(d, t, chem, prot[:, :2])

    def test_balanced_mass(self):
        x = sequence_coverage(
            [0, 0, 1],
            [0, 1, 0],
            [[1.0, 1.0]],
            [[1.0, 0.0]],
            degree=1,
            power=1,
            nearest=None,
        )
        np.testing.assert_allclose(np.exp(x.conditional), [0.75 / 1.25])
        np.testing.assert_allclose(x.enrichment, [0.0], atol=1.0e-12)
