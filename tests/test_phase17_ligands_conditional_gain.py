"""Generated-data checks for conditional gain."""

import unittest
from importlib.util import find_spec

if any(find_spec(k) is None for k in ["numpy", "scipy"]):
    raise unittest.SkipTest("Optional numerical dependencies unavailable.")

from itertools import combinations

import numpy as np
from scipy.special import softmax

from aigis.phase17.ligands.conditional_gain import (
    apply,
    covariance,
    moments,
    profile,
    update,
)


class Fixed(unittest.TestCase):
    def test_complement_and_second_moment(self):
        rng = np.random.default_rng(4759)
        z = rng.normal(size=(90, 8))
        z[:20, 1:5] = 0.8
        mask = rng.random(z.shape) > 0.25
        c = (rng.integers(0, 2, size=z.shape) * mask).sum(1)
        p, F = covariance(z, mask, c)
        for i, k in enumerate(c):
            subsets = list(combinations(np.flatnonzero(mask[i]), k))
            indicator = np.zeros((len(subsets), 8))
            for row, subset in enumerate(subsets):
                indicator[row, list(subset)] = 1.0
            prob = softmax(indicator @ z[i])
            raw = prob @ indicator
            np.testing.assert_allclose(p[i], raw, atol=1.0e-11)
            truth = indicator.T @ (prob[:, None] * indicator) - np.outer(raw, raw)
            np.testing.assert_allclose(F[i], truth, atol=1.0e-11)
        p2, F2 = covariance(-z, mask, mask.sum(1) - c)
        np.testing.assert_allclose(p, mask - p2, atol=1.0e-11)
        np.testing.assert_allclose(F, F2, atol=1.0e-11)

    def test_contrast(self):
        rng = np.random.default_rng(2918)
        n, k, d = 220, 9, 5
        x = rng.normal(size=(n, k, d))
        z = x[..., 0]
        y = z + 0.32 * x[..., 1] + rng.normal(size=z.shape) > 0.0
        mask = rng.random(z.shape) > 0.05
        rows, curve = profile(z, y, mask)
        m = moments(x, rows, curve, block=17)
        p = update(m, [1, 2, 3], [0])
        self.assertGreater(p[1], 0.0)
        self.assertGreater(p @ m.gradient, 0.0)
        self.assertLessEqual(curve.scale**2 * (p @ m.information @ p), 0.22**2 + 1.0e-8)
        self.assertLess(abs((m.information @ p)[0]), 1.0e-4)
        off = rng.normal(size=(n, 1, d))
        rows, curve = profile(z + off[..., 0], y, mask)
        t = moments(x + off, rows, curve, block=21)
        np.testing.assert_allclose(m.information, t.information, atol=1.0e-10)
        np.testing.assert_allclose(m.gradient, t.gradient, atol=1.0e-10)
        np.testing.assert_allclose(apply(x, p), apply(x + off, p), atol=1.0e-9)
