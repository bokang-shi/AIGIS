"""Check exact swap utility, evidence controls and training on generated profiles."""

import unittest
from importlib.util import find_spec

if any(find_spec(name) is None for name in ("numpy", "scipy")):
    raise unittest.SkipTest("Optional fusion dependencies unavailable")

import numpy as np

from aigis.phase17.ligands.view_fusion import (
    CandidateScores,
    Interventions,
    correction,
    fields,
    fit_correction,
    pair_derivative,
    swap_cost,
    swap_mass,
)


def frame(n=24, k=16):
    rng = np.random.default_rng(89172)
    a, b, c, d, e = rng.normal(size=(5, n, k))
    keep = np.zeros((n, k), bool)
    keep[:, 3] = True
    base = CandidateScores(a, b, keep)
    extra = rng.normal(size=(n, k, 3))
    return base, extra, Interventions(e, c, d, a)


class FusionTest(unittest.TestCase):
    def test_exact_swap_cost(self):
        def score(y, budget):
            v = y[:budget]
            return np.array(
                [v.sum(), (v * np.cumsum(v) / np.arange(1, len(v) + 1)).sum()]
            )

        rng = np.random.default_rng(8492)
        n, k = 23, 8
        observed = rng.uniform(size=(n, k)) < 0.33
        order = rng.permuted(np.broadcast_to(np.arange(k), (n, k)), axis=1)
        for budget in (1, 3, 7, 8):
            i, j, h, a = swap_cost(observed, order, budget)
            w = swap_mass(h, a, i, k)
            targets = np.bincount(i // k, weights=w, minlength=n)
            np.testing.assert_allclose(
                targets, np.any(observed, 1) & ~np.all(observed, 1)
            )
            for p, b, dh, da in zip(i, j, h, a, strict=True):
                self.assertEqual(p // k, b // k)
                row = p // k
                y = observed[row].copy()
                self.assertTrue(y[p % k] and not y[b % k])
                before = score(y[order[row]], budget)
                y[p % k], y[b % k] = False, True
                difference = np.abs(score(y[order[row]], budget) - before)
                np.testing.assert_allclose(difference, [dh, da], atol=1.0e-12)

    def test_pair_derivative(self):
        i = np.array([1, 1, 3, 5, 5, 5])
        j = np.array([0, 2, 0, 0, 2, 4])
        w = np.linspace(0.2, 0.6, len(i))
        s = np.linspace(-1.0, 0.8, 6)

        def cost(x):
            return np.logaddexp(0.0, x[j] - x[i]) @ w

        g, h = pair_derivative(s, i, j, w)
        for k, d in enumerate(np.eye(6) * 1.0e-4):
            self.assertAlmostEqual((cost(s + d) - cost(s - d)) / 2.0e-4, g[k], places=6)
            self.assertAlmostEqual(
                (cost(s + d) + cost(s - d) - 2.0 * cost(s)) / 1.0e-8, h[k], places=5
            )

    def test_interventions(self):
        base, extra, v = frame()
        graph, text, coupling = v.effects()
        np.testing.assert_allclose(graph + text, v.both - v.neither, atol=1.0e-6)
        np.testing.assert_allclose(
            coupling, v.both + v.neither - v.graph - v.language, atol=1.0e-6
        )
        masked = Interventions(v.graph, v.graph, v.neither, v.neither)
        _, miss, interaction = masked.effects()
        np.testing.assert_array_equal(miss, 0.0)
        np.testing.assert_array_equal(interaction, 0.0)
        full = fields(base, extra, [v], mode="resolved")
        pair = fields(base, extra, [v], mode="paired")
        fake = fields(base, extra, [v], mode="permuted")
        np.testing.assert_array_equal(pair, full[:, :, :-2])
        np.testing.assert_array_equal(pair, fake[:, :, :-2])
        np.testing.assert_array_equal(np.sort(full, axis=1), np.sort(fake, axis=1))
        self.assertGreater(np.max(np.abs(full - fake)), 0.0)
        with self.assertRaises(ValueError):
            fields(base, extra, mode="resolved")

    def test_preserve_required_memberships(self):
        base, _, _ = frame()
        pos = base.order(budget=10)
        np.testing.assert_array_equal(base.full_order()[:, :10], pos)
        self.assertTrue(np.all(np.any(pos == 3, axis=1)))
        with self.assertRaises(ValueError):
            base.order(budget=20)

    @unittest.skipUnless(find_spec("lightgbm"), "Optional boosting library unavailable")
    def test_fit(self):
        base, extra, v = frame(480)
        labels = (extra[:, :, 0] > 1.1).astype("f")
        x = fields(base, extra, [v], mode="resolved")
        model = fit_correction(base, x, labels, rounds=7)
        result = correction(model, x)
        self.assertTrue(np.isfinite(result).all())
        self.assertGreater(
            float(result[labels == 1].mean()), float(result[labels == 0].mean())
        )
        np.testing.assert_array_equal(base.order(result).shape, (480, 10))
