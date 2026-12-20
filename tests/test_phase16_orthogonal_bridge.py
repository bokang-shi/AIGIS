"""Unit tests for the two-gate drug/receptor evidence correction."""

import unittest

import numpy as np
from aigis.phase16.orthogonal_bridge import fit_policy


class TestSeparated(unittest.TestCase):
    @staticmethod
    def small():
        rng = np.random.default_rng(1443)
        d = np.repeat(np.arange(96), 8)
        p = np.tile(np.arange(8), 96)
        attrs = rng.normal(size=(96, 5))[d]
        receptor = rng.normal(size=(8, 5))[p]
        scores = np.column_stack(
            [rng.normal(size=(96, 2))[d], rng.normal(size=(len(d), 2))]
        )
        role = attrs[:, 0] > 0
        y = np.where(role, scores[:, 2], scores[:, 3]) + 0.50 * scores[:, 0] > 0
        return scores, attrs, np.column_stack([attrs, receptor]), y, d, p, role

    def test_response_is_separate(self):
        s, l, x, y, d, p, role = self.small()
        model = fit_policy(s, l, x, y, d, p, role=role, guide=0.1)
        result, drug, pair, _prob, link = model.predict(s, l, x)
        np.testing.assert_allclose((drug + pair - model.offset) / model.spread, result)
        np.testing.assert_allclose(drug.reshape(-1, 8).std(1), 0.0, atol=1.0e-12)
        self.assertGreater(link[role].mean(), link[~role].mean())
        self.assertGreater((result[y].mean() - result[~y].mean()), 0.5)
        sample = np.array([2, 32, 89])
        sub, *_ = model.predict(s[sample], l[sample], x[sample])
        np.testing.assert_allclose(result[sample], sub)

    def test_no_candidate_inputs_in_marginal(self):
        s, l, x, y, d, p, _ = self.small()
        with self.assertRaises(ValueError):
            fit_policy(s, x, x, y, d, p)
        with self.assertRaises(ValueError):
            fit_policy(s[:, ::-1], l, x, y, d, p)

    def test_constant(self):
        s, l, x, y, d, p, _ = self.small()
        model = fit_policy(s, l[:, :0], x[:, :0], y, d, p, fixed=(0.15, 0.73))
        _, _, _, a, b = model.predict(s, l[:, :0], x[:, :0])
        np.testing.assert_allclose(a, 0.15)
        np.testing.assert_allclose(b, 0.73)
