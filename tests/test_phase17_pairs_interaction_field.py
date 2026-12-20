"""Synthetic evidence and permutation controls."""

import unittest
from importlib.util import find_spec

if find_spec("torch") is None:
    raise unittest.SkipTest("Requires torch")
else:
    import itertools

    import numpy as np
    import torch

    from aigis.phase17.pairs.interaction_field import (
        InteractionField,
        interaction_features,
        neighbourhood_moments,
    )


class FieldTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1321)
        self.d = np.exp(rng.normal(size=(3, 6, 2)))
        self.p = np.exp(rng.normal(size=(3, 6, 2)))
        self.y = np.repeat([0, 1], 3)

    def test_conditional_independence(self):
        raw = neighbourhood_moments(self.d, self.p, self.y)
        for i, y in enumerate((0, 1)):
            orders = list(itertools.permutations(np.flatnonzero(self.y == y)))
            x = self.d[:, self.y == y]
            null = np.mean(
                [x.transpose(0, 2, 1) @ self.p[:, j] / 3 for j in orders], axis=0
            )
            donor_mean = raw[:, i, 4:6, None] * raw[:, i, None, 6:]
            np.testing.assert_allclose(null, donor_mean)
            raw[:, i, :4] = null.reshape(len(null), -1)
        _, _, condition = interaction_features(raw, 2, 2)
        np.testing.assert_allclose(condition, 0.0, atol=1.0e-12)

    def test_equivariance(self):
        q = neighbourhood_moments(self.d, self.p, self.y)
        j = np.arange(len(self.y))[::-1]
        f = neighbourhood_moments(self.d[:, j], self.p[:, j], self.y[j])
        np.testing.assert_allclose(q, f)
        original = interaction_features(q, 2, 2)
        reverse = interaction_features(q[:, ::-1], 2, 2)
        for x, r in zip(original, reverse):
            np.testing.assert_allclose(x[:, 0], -r[:, 0])
            np.testing.assert_allclose(x[:, 1], r[:, 1])

    def test_query_and_mask(self):
        q = neighbourhood_moments(self.d, self.p, self.y)
        a, b, c = [
            torch.tensor(v, dtype=torch.float32) for v in interaction_features(q, 2, 2)
        ]
        x = torch.ones((len(q), 3))
        for mode in ("field", "nopair", "both", "support", "difference"):
            model = InteractionField(3, 2, 8, variant=mode).eval()
            full = model(a, b, c, x)
            individual = model(a[:1], b[:1], c[:1], x[:1])
            torch.testing.assert_close(individual, full[:1])
            if mode == "nopair":
                torch.testing.assert_close(full, model(a, b, c + 10, x))
            if mode == "field":
                torch.testing.assert_close(full, model(a, b, c, x + 2))

    def test_missing_outcomes(self):
        with self.assertRaises(ValueError):
            neighbourhood_moments(self.d, self.p, np.zeros_like(self.y))


if __name__ == "__main__":
    unittest.main()
