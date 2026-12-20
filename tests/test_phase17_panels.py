"""Tiny independent examples, free of assay data."""

from __future__ import annotations

import importlib.util
import unittest
from io import BytesIO

if any(importlib.util.find_spec(module) is None for module in ("numpy", "scipy")):
    raise unittest.SkipTest("NumPy and SciPy are required for the panel correction")

import numpy as np

from aigis.phase17.panels import (
    assay_weights,
    fit,
    predict,
    rank_cells,
    reference_contrast,
)


class PanelTest(unittest.TestCase):
    def setUp(self):
        self.pairs = np.array([[0, 0], [0, 1], [1, 0], [1, 1], [2, 0], [3, 2]])
        self.y = np.array([0, 1, 1, 0, 1, 0])
        self.d = np.array([[[1.0, 1.0, 0.2, 0.1]], [[0.2, 0.7, 0.1, 0.4]]])
        self.t = np.array([[[0.8, 0.6, 0.1]], [[0.3, 0.9, 0.8]]])
        self.q = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])

    def test_mass(self):
        du = np.array([2, 2, 2, 2, 1, 1])
        dv = np.array([3, 2, 3, 2, 3, 1])
        base = (du * dv) ** (-0.42)
        for k, w in [
            ("balanced", base),
            ("opportunity", base / np.sqrt(1 + (du - 1) * (dv - 1))),
            ("repeated", base / np.sqrt([2, 2, 2, 2, 1, 1])),
            ("reversal", base * np.sqrt([0.75, 0.75, 0.75, 0.75, 0.5, 0.5])),
        ]:
            u = assay_weights(self.pairs, self.y, method=k)
            np.testing.assert_allclose(u, w / w.mean(), rtol=2.0e-7)
        np.testing.assert_equal(
            assay_weights(self.pairs, self.y), assay_weights(self.pairs, 1 - self.y)
        )

    def test_count_and_ties(self):
        x = rank_cells(self.d, self.t, self.q, self.pairs, self.y, method="uniform")
        self.assertEqual(x.shape, (4, 1, 1, 6, 6, 2))
        np.testing.assert_array_equal(x[:2, ..., 0, :, :], 0.0)
        np.testing.assert_array_equal(x[0, 0, 0, 1, 0, :], [2.0, 1.0])
        np.testing.assert_array_equal(x[2, 0, 0, 0, 0, :], [1.0, 0.0])
        np.testing.assert_array_equal(x[:, :, 0, 5, 5, :], np.full((4, 1, 2), 3.0))

    def test_order_and_duplicate(self):
        x = rank_cells(self.d, self.t, self.q, self.pairs, self.y)
        r = np.array([4, 3, 1, 2, 5, 0])
        alt = rank_cells(self.d, self.t, self.q, self.pairs[r], self.y[r])
        np.testing.assert_allclose(x, alt, atol=1.0e-5)
        with self.assertRaises(ValueError):
            assay_weights(np.vstack((self.pairs, self.pairs[0])), np.append(self.y, 1))

    def test_readout(self):
        d, t = (np.concatenate((axis, 1.0 - axis), 1) for axis in (self.d, self.t))
        x = rank_cells(d, t, self.q, self.pairs, self.y)
        labels = np.array([1, 0, 1, 0])
        for style in (False, True):
            state = fit(
                x,
                np.zeros(4),
                labels,
                *self.q.T,
                np.array([0, 0, 1, 1]),
                exposure_only=style,
            )
            with BytesIO() as f:
                np.savez(f, **state)
                f.seek(0)
                with np.load(f, allow_pickle=False) as model:
                    p = predict(model, x)
                    self.assertEqual(p.shape, (4,))
                    self.assertTrue(np.isfinite(p).all())
                    np.testing.assert_allclose(p, predict(state, x), atol=1.0e-8)
            if style:
                changed = rank_cells(d, t, self.q, self.pairs, 1 - self.y)
                np.testing.assert_allclose(predict(state, changed), p, atol=1.0e-8)

    def test_contrast(self):
        p = reference_contrast(
            [1.0, 2.0], [[1.0, 0.0], [4.0, 1.0]], [[0.9, 0.9], [0.7, 0.0]]
        )
        np.testing.assert_allclose(p, [1.4, 2.8], atol=1.0e-8)
        with self.assertRaises(ValueError):
            reference_contrast([1.0], [[1.0]], [[1.0, 2.0]])
