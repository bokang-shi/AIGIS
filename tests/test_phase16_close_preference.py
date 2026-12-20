"""Synthetic checks of selectivity comparisons and ranking order."""

import unittest

import numpy as np
from aigis.phase16.close_preference import compare, fixed_rule, rank_candidates
from aigis.phase16.response_visibility import fit_odds


class TestPreferences(unittest.TestCase):
    def test_antisymmetry(self):
        a = np.array([0, 0.09, 0.10, 0.11, 0.05])
        d = np.array([0, -0.25, -0.25, -0.25, 0.0])
        np.testing.assert_array_equal(compare(a, d), [0, -1, 1, 1, 1])
        np.testing.assert_array_equal(compare(a, d), -compare(-a, -d))

    def test_no_margin(self):
        rng = np.random.default_rng(71)
        x, y = rng.normal(size=(2, 13))
        r = rank_candidates(x, y, margin=0.0)
        np.testing.assert_array_equal(r.order, np.argsort(-x - 0.12 * y))

    def test_known_cycle(self):
        # High vs middle and middle vs low depend on the transferred score.
        # The endpoints use the baseline combination. Each one wins once.
        out = rank_candidates([0.16, 0.08, 0.0], [0.0, 0.10, 0.20])
        np.testing.assert_array_equal(out.wins, [1, 1, 1])
        np.testing.assert_array_equal(out.order, [0, 1, 2])

    def test_unchanged(self):
        out = rank_candidates([-0.01, 0.02, 0.03], [0.0, 0.0, 0.0])
        np.testing.assert_array_equal(out.order, [2, 1, 0])

    def test_frozen_measured_control(self):
        rng = np.random.default_rng(21)
        molecule, protein = np.indices((20, 12)).reshape(2, -1)
        scores = rng.normal(size=(240, 2))
        features = rng.normal(size=(240, 3))
        y = rng.integers(0, 2, 240)
        rule = fit_odds(scores, features, y, molecule, protein)
        frozen = fixed_rule(rule, scores, features)
        z, p = frozen.delta(scores, features)
        np.testing.assert_allclose(p, 1.0 - 1.0e-9)
        np.testing.assert_allclose([z.mean(), z.std()], [0.0, 1.0], atol=1.0e-8)
        self.assertEqual(rule.prior, 0.35)
        np.testing.assert_allclose(z[:12], frozen.delta(scores[:12], features[:12])[0])
