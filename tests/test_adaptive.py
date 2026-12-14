"""The molecular extension needs no new dependency and no private data for these tests."""

import unittest
from importlib.util import find_spec

import numpy as np


@unittest.skipUnless(find_spec("scipy"), "requires the transfer extra")
class Adaptive(unittest.TestCase):
    def test_support_preserves_the_untrained_class(self):
        from aigis.transfer._adaptive import _keep_mass

        e = np.array([0.15, 0.2, 0.5, 0.15])
        d = np.array([1e-15, 0.2, 0.15, 0.65])
        s = np.array([0.0, 0.2, 1.0, 1.0])
        got = _keep_mass(np.log(e), 0.5 * (np.log(e) + np.log(d)), s)
        mixed = s * np.sqrt(e * d)
        expected = e * (1.0 - s) + (e @ s) * mixed / mixed.sum()
        np.testing.assert_allclose(got, expected, atol=1e-10)
        self.assertAlmostEqual(got[0], 0.15)
        self.assertAlmostEqual(got.sum(), 1.0)

    def test_no_support_and_full_support(self):
        from aigis.transfer._adaptive import _keep_mass

        e = np.array([0.4, 0.6])
        d = np.array([0.6, 0.4])
        np.testing.assert_allclose(
            _keep_mass(np.log(e), 0.5 * (np.log(e) + np.log(d)), np.zeros(2)), e
        )
        np.testing.assert_allclose(
            _keep_mass(np.log(e), 0.5 * (np.log(e) + np.log(d)), np.ones(2)), [0.5, 0.5]
        )

    def test_sparse_encoding_preserves_bit_positions(self):
        from rdkit import DataStructs

        from aigis.transfer._adaptive import encode

        fps = [DataStructs.ExplicitBitVect(2048) for _ in range(5)]
        with self.assertRaisesRegex(ValueError, "no fingerprint"):
            encode(fps)
        for a, b in [(0, 0), (0, 2047), (2, 91), (2, 92)]:
            fps[a].SetBit(b)
        r, v = encode(fps)
        np.testing.assert_array_equal(r, [0, 2047, 4096 + 91, 4096 + 92])
        np.testing.assert_allclose(v, [16.0] * 4)
        self.assertEqual(v.dtype, np.float32)

    def test_molecular_logits_cannot_penalize_an_unseen_protein(self):
        from aigis.transfer._adaptive import adapt

        raw = np.zeros((3, 3), dtype="f")
        direct = np.zeros_like(raw)
        direct[0] = [-100.0, -100.0, -20.0]
        direct[1, 2] = 8.0
        counts = np.array([[0.0, 12.0, 5.0], [0.0, 10.0, 0.0]], dtype="f")
        p, u, c = adapt(
            raw,
            direct,
            counts,
            threshold=5.0,
            cost=0.5,
            coefficients={"intercept": [0.0] * 3, "scale": [0.0] * 3, "offset": [0.0]},
        )
        self.assertAlmostEqual(float(p[0]), 1 / 3, places=6)
        self.assertAlmostEqual(float(p[0] - u[0]), 1 / 12, places=6)
        self.assertAlmostEqual(float(p.sum()), 1.0, places=6)
        self.assertEqual(c, 0.5)
        self.assertTrue((u <= p).all())

    def test_supported_negative_changes_cost_without_becoming_a_negative_label(self):
        from aigis.transfer._adaptive import adapt

        raw = np.zeros((2, 3))
        direct = np.array([[0.0, 0.0, 2.0], [0.0, 0.0, 2.0]])
        counts = np.array([[7, 7], [0, 13]], dtype="f")
        p, u, c = adapt(
            raw,
            direct,
            counts,
            threshold=5.0,
            cost=0.5,
            coefficients={"intercept": [0.0] * 3, "scale": [0.0] * 3, "offset": [0.0]},
        )
        self.assertEqual(c, 0.5)
        self.assertEqual(p[0], p[1])
        self.assertLess(u[0], u[1])
        self.assertAlmostEqual(float(p[0] - u[0]), 0.125)

    def test_calibration_scales_and_offset(self):
        from scipy.special import expit, softmax

        from aigis.transfer._adaptive import adapt, distributions

        ref = np.array([[1.0, 0.0, 2.0], [0.0, 0.0, 1.0]])
        mol = np.array([[1.0, 0.0, 1.0], [0.0, 0.0, 0.0]])
        coefficients = {
            "intercept": [0.0] * 3,
            "scale": np.log([2.0, 1.0, 0.5]),
            "offset": [0.125],
        }
        p, u, cost = adapt(
            ref,
            mol,
            np.full((2, 2), 8.0),
            threshold=5.0,
            cost=0.5,
            coefficients=coefficients,
        )
        expected = softmax(distributions(ref)[:, 0] + distributions(mol)[:, 0])
        np.testing.assert_allclose(p, expected, rtol=1e-6)
        np.testing.assert_allclose(
            (p - u) / cost, 0.5 * expit(-np.array([0.875, 0.375])), rtol=1e-6
        )

    def test_verified_data_registry(self):
        from aigis.transfer.resources import registry

        bundles = registry()
        old = bundles["transfer-paper-20261213"]["files"]
        adaptive = bundles["transfer-fused34-01"]["files"]
        self.assertEqual(
            set(adaptive) - set(old), {"molecular_I.npz", "molecular_A.npz"}
        )
        for name in ("models.npz", "A.npz", "I.npz", "proteins.npz"):
            self.assertEqual(adaptive[name], old[name])
