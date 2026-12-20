"""Generated-data checks for retention moments."""

import unittest
from importlib.util import find_spec

if any(find_spec(k) is None for k in ["numpy"]):
    raise unittest.SkipTest("Optional numerical dependencies unavailable.")

from itertools import product

import numpy as np

from aigis.phase17.ligands.assay.retention_moments import (
    _integrators,
    exchange_moments,
    uncertainty_bound,
)


class Replacement(unittest.TestCase):
    def test_polynomials(self):
        for k in [1, 2, 7, 64, 65, 128]:
            x, w, v = _integrators(k)
            n = np.arange(k, dtype=float)
            terms = x[:, None] ** n
            np.testing.assert_allclose(w @ terms, 1.0 / (n + 1.0), rtol=1.0e-10)
            np.testing.assert_allclose(v @ terms, 1.0 / (n + 1.0) ** 2, rtol=1.0e-10)

    def test_full_profile(self):
        p = np.array([[0.14, 0.48, 0.15, 0.61, 0.45], [0.12, 0.5, 1.0, 0.0, 0.06]])
        selected = np.array([[2, 3], [4, 0]])
        mean, square, sd = exchange_moments(p, selected)
        observed = np.zeros_like(mean)
        raw = np.zeros_like(mean)
        for bits in product((0, 1), repeat=p.shape[1]):
            y = np.asarray(bits)
            w = np.where(y, p, 1.0 - p).prod(1)[:, None, None]
            delta = (y[None, None, :] - y[selected][:, :, None]) / max(y.sum(), 1)
            observed += w * delta
            raw += w * delta**2
        np.testing.assert_allclose(mean, observed, atol=1.0e-13)
        np.testing.assert_allclose(square, raw, atol=1.0e-13)
        np.testing.assert_allclose(
            sd, np.sqrt(np.maximum(0.0, raw - observed**2)), atol=1.0e-12
        )

    def test_unknown_covariance(self):
        p = np.array([[1.0, 0.0], [0.0, 0.0]])
        _, _, sd = exchange_moments(p, np.array([[0], [1]]))
        np.testing.assert_allclose(sd, 0.0, atol=1.0e-7)
        np.testing.assert_allclose(
            uncertainty_bound(sd + 1.0, sd + 2.0, np.array([1.0, 2.0]))[:, 0, 0],
            [3.0, 5.0],
        )
        with self.assertRaises(ValueError):
            exchange_moments(p, np.array([[1, 1], [1, 0]]))
