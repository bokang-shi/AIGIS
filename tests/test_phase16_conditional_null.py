"""Pure NumPy, exhaustive checks of the activity-margin expectation."""

import unittest
from itertools import combinations, product

import numpy as np
from aigis.phase16.conditional_null import conditioned_signature, project, response_null


def enumerate_margins(s, a, g):
    choices = []
    for group in np.unique(g):
        selected = np.flatnonzero(g == group)
        choices.append(tuple(combinations(selected, sum(a[selected]))))
    values = []
    for labels in product(*choices):
        y = np.zeros_like(a)
        for arm in labels:
            y[list(arm)] = 1
        values.append((s[y == 1].max() - s[y == 0].max()) / max(0.02, s.max()))
    return np.mean(values), np.std(values)


class TestConditionalNull(unittest.TestCase):
    def test_exact(self):
        # Includes ties, a zero maximum, unequal label counts and a stratum
        # with only active responses. No external assets are needed.
        rng = np.random.default_rng(3001)
        for n in (3, 6, 9, 11):
            for _ in range(20):
                s = rng.integers(0, 9, n) / 10
                y = rng.integers(0, 2, n)
                y[:2] = [0, 1]
                groups = rng.integers(0, 3, n)
                for g in (groups, np.zeros(n, int)):
                    observed, mean, sd = response_null(s, y, g)
                    np.testing.assert_allclose(
                        [mean, sd], enumerate_margins(s, y, g), atol=2e-8
                    )
                    opposite = response_null(s, 1 - y, g)
                    np.testing.assert_allclose(
                        opposite, [-observed, -mean, sd], atol=2e-8
                    )

    def test_no_evidence(self):
        s = np.zeros(4)
        out = response_null(s, [1, 1, 0, 0])
        self.assertEqual(out, (0.0, 0.0, 0.0))
        self.assertEqual(conditioned_signature(*out), 0.0)
        with self.assertRaises(ValueError):
            response_null(s, [1, 1, 1, 1])

    def test_decomposition(self):
        p, q = project(np.array([1, -1, 0.5]), np.ones((3, 3)))
        self.assertAlmostEqual(p, 1.0 / 6)
        np.testing.assert_allclose(q, 0.0, atol=1.0e-14)
        _, out = project([1, -1], [[1, 0], [0, 1]])
        self.assertAlmostEqual(out[0], -out[1])
        self.assertGreater(out[0], 0.0)


if __name__ == "__main__":
    unittest.main()
