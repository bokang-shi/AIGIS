"""A synthetic role-switch problem with a known ligand-dependent assignment."""

from unittest import TestCase

import numpy as np
from aigis.phase16.adaptive_bridge import train_bridge


class TestBridge(TestCase):
    def test_choice_and_controls(self):
        rng = np.random.default_rng(827)
        n = 1300
        experts = rng.normal(size=(n, 2))
        x = rng.uniform(-2, 2, size=(n, 2))
        y = (np.where(x[:, 0] > 0, experts[:, 0], experts[:, 1]) > 0).astype(int)
        group, receptor = np.arange(n) // 10, np.arange(n) % 10
        r, q = slice(0, 1000), slice(1000, None)
        for amplitude in (False, True):
            m = train_bridge(
                experts[r],
                x[r],
                y[r],
                group[r],
                receptor[r],
                regularization=0.002,
                reliability=amplitude,
            )
            score, weight = m.predict(experts[q], x[q])
            self.assertGreater(np.mean((score > 0) == y[q]), 0.86)
            self.assertGreater(weight[x[q, 0] > 1].mean(), 0.85)
            self.assertLess(weight[x[q, 0] < -1].mean(), 0.15)
            small, tiny = m.predict(experts[q][:3], x[q][:3])
            np.testing.assert_allclose(score[:3], small, atol=1.0e-12)
            np.testing.assert_allclose(weight[:3], tiny, atol=1.0e-12)
        empty = np.empty((n, 0))
        flat = train_bridge(experts[r], empty[r], y[r], group[r], receptor[r])
        fixed, w = flat.predict(experts[q], empty[q])
        self.assertAlmostEqual(float(np.std(w)), 0.0)
        self.assertLess(np.mean((fixed > 0) == y[q]), 0.84)
        forced = train_bridge(
            experts[r], empty[r], y[r], group[r], receptor[r], known_weight=0.5
        )
        _, w = forced.predict(experts[q], empty[q])
        np.testing.assert_allclose(w, 0.5)

    def test_invalid_labels(self):
        with self.assertRaises(ValueError):
            train_bridge(
                np.ones((4, 2)), np.zeros((4, 1)), np.ones(4), range(4), range(4)
            )
