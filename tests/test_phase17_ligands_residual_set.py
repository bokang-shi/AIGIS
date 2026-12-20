"""Generated-data checks for residual set."""

import unittest
from importlib.util import find_spec

if any(find_spec(k) is None for k in ["numpy", "lightgbm", "scipy"]):
    raise unittest.SkipTest("Optional numerical dependencies unavailable.")

import numpy as np

from aigis.phase17.ligands.residual_set import calibration, fit_offset, offset, row_mass


class Residual(unittest.TestCase):
    def test_mass(self):
        size = np.arange(1, 24)
        w = row_mass(size, 24, balance=True)
        info = size * (24.0 - size) / 24.0
        np.testing.assert_allclose(info * w, info.mean())
        np.testing.assert_array_equal(w, w[::-1])
        with self.assertRaises(ValueError):
            row_mass(np.array([0, 2]), 4, balance=True)

    def test_trained_parent(self):
        r = np.random.default_rng(913)
        prior = r.normal(size=(832, 9))
        extra = r.normal(size=prior.shape)
        outcome = prior + extra + r.normal(size=prior.shape) > 1.0
        _, _, scale = calibration(prior, outcome)
        altered = prior + r.normal(size=len(prior))[:, None]
        np.testing.assert_allclose(
            scale, calibration(altered, outcome)[-1], atol=1.0e-6
        )
        fields = {"secondary": extra}
        train = np.arange(724)
        model, coefficient = fit_offset(fields, train, outcome, prior, rounds=12)
        test = np.arange(724, len(prior))
        scores = offset(model, coefficient, fields, test)
        self.assertTrue((np.abs(scores) <= 0.45).all())
        self.assertGreater(np.sum(scores * extra[test]), 0.0)
        np.testing.assert_allclose(
            coefficient, calibration(prior[train], outcome[train])[-1]
        )
