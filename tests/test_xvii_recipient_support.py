"""Small caller-owned support examples. No fitted assets or historical data."""

import unittest

import numpy as np

from aigis.phase17.protein.reliability import RecipientSupport, describe_support


def example():
    rng = np.random.default_rng(3001)
    shape = (70, 13)
    a = {
        k: rng.uniform(0.0, 0.5, shape)
        for k in ("seq", "esm", "family", "mf", "physical", "pathway")
    }
    a["pfam"] = np.zeros(shape)
    a["pfam"][:35, 0] = 1
    a["seq"][:35, 0] = 0.65
    return a, np.arange(13) + 1, np.arange(13) % 3


class TestRecipientSupport(unittest.TestCase):
    def test_reorder_and_reload(self):
        views, n, y = example()
        x = describe_support(views, n, y)
        truth = np.full(len(x["seq"]), 10)
        hits = np.where(x["linked"], 8, 1)
        model = RecipientSupport.fit(x, truth, hits)
        value, band = model.predict(x)
        self.assertGreater(value[:35].mean(), value[35:].mean())
        self.assertGreater(band[:35].mean(), band[35:].mean())
        other = RecipientSupport.load(model.state())
        ix = np.arange(len(n))[::-1]
        z = describe_support({k: v[:, ix] for k, v in views.items()}, n[ix], y[ix])
        p, _ = other.predict(z)
        np.testing.assert_allclose(value, p, atol=3.0e-6)
        one = {k: v[:1] for k, v in x.items()}
        np.testing.assert_allclose(model.predict(one)[0], value[:1], atol=1.0e-10)

    def test_missing_labels_are_ignored(self):
        x = describe_support(*example())
        trials = np.full(len(x["seq"]), 8)
        trials[:7] = 0
        hits = np.minimum(trials, np.where(x["linked"], 6, 3))
        full = RecipientSupport.fit(x, trials, hits)
        subset = RecipientSupport.fit(
            {k: v[7:] for k, v in x.items()}, trials[7:], hits[7:]
        )
        for within in (False, True):
            a, b = full.predict(x, within_group=within)
            c, d = subset.predict(x, within_group=within)
            np.testing.assert_allclose(a, c)
            np.testing.assert_array_equal(b, d)

    def test_reject_unaligned_or_impossible_inputs(self):
        views, n, y = example()
        with self.assertRaises(ValueError):
            describe_support(views, n, y + 50)
        with self.assertRaises(ValueError):
            describe_support(dict(views, esm=views["esm"][:, :4]), n, y)
        z = describe_support(views, n, y)
        with self.assertRaises(ValueError):
            RecipientSupport.fit(z, np.ones(70), np.full(70, 3))


if __name__ == "__main__":
    unittest.main()
