"""End-to-end, synthetic demonstration. Run with Python's unittest."""

import unittest

import numpy as np
from aigis.phase16.response_visibility import (
    Panel,
    design,
    fit_odds,
    maxima,
    protein_affinity,
    sequence_proximity,
)


class TestTransfer(unittest.TestCase):
    def test_formula(self):
        fp = np.zeros((2, 5, 256), "u1")
        fp[0, :, 0] = 1
        fp[1, :, 0] = 3
        values, n = maxima(fp, fp, [0, 1, 1], [0, 0, 1], [1, 0, 1], 2)
        np.testing.assert_array_equal(n, [[1, 1], [0, 1]])
        np.testing.assert_allclose(values[0], [[2 / 3, 1.0], [0.0, 2 / 3]], atol=1.0e-7)
        panel = Panel(values, n, np.ones((1, 2)), np.zeros((1, 2)))
        mean, _ = panel.evaluate(np.arange(2), np.array([0, 0]), True)
        np.testing.assert_allclose(mean, [1 / 6, -1 / 6], atol=1.0e-7)
        centred, _ = panel.evaluate(np.arange(2), np.array([0, 0]), False)
        np.testing.assert_allclose(centred, [0, 0], atol=1.0e-7)

    def test_synthetic(self):
        rng = np.random.default_rng(56)
        fingerprints = rng.integers(0, 256, size=(45, 5, 256), dtype=np.uint8)
        bank = rng.integers(0, 256, size=(24, 5, 256), dtype=np.uint8)
        d = np.arange(24)
        p = d // 4
        y = d % 2
        query = [rng.normal(size=(9, 2, 3, 16)), rng.normal(size=(9, 2, 3, 20))]
        ref = [rng.normal(size=(6, 2, 3, 16)), rng.normal(size=(6, 2, 3, 20))]
        esm = protein_affinity(query, ref)
        aa = list("ACDEFGHIKLMNPQRSTVWY")
        sequences = ["".join(rng.choice(aa, size=n)) for n in range(36, 51)]
        kmer = sequence_proximity(sequences[:9], sequences[9:])
        measured = Panel(*maxima(fingerprints, bank, d, p, y, 6), esm, kmer)
        broad = Panel(*maxima(fingerprints, bank, d, p, np.ones(24, int), 6), esm, kmer)
        compound = np.repeat(np.arange(45), 9)
        candidate = np.tile(np.arange(9), 45)
        scores, x = design(
            measured,
            broad,
            rng.normal(size=(45, 14)),
            np.unpackbits(fingerprints[:, 0], axis=1).sum(1),
            sequences[:9],
            compound,
            candidate,
        )
        self.assertEqual(x.shape, (405, 46))
        self.assertEqual(scores.shape, (405, 2))
        label = rng.integers(0, 2, len(x))
        r = (compound < 35) & (candidate < 7)
        i = (compound >= 35) & (candidate >= 7)
        model = fit_odds(scores[r], x[r], label[r], compound[r], candidate[r])
        base = rng.normal(size=i.sum())
        value, weight = model.predict(base, scores[i], x[i])
        self.assertTrue(np.isfinite(value).all())
        self.assertTrue(((weight > 0) & (weight < 1)).all())
        v2, w2 = model.predict(base[:2], scores[i][:2], x[i][:2])
        np.testing.assert_allclose(value[:2], v2)
        np.testing.assert_allclose(weight[:2], w2)

    def test_shared_gate(self):
        # When the conditional gate has no predictors it is the same
        # as the constant fit. The configured prior is recovered exactly.
        rng = np.random.default_rng(2)
        scores = rng.normal(size=(90, 2))
        x = np.empty((90, 0))
        rule = fit_odds(
            scores, x, rng.integers(0, 2, 90), np.arange(90) // 3, np.arange(90) % 3
        )
        _, w = rule.delta(scores, x)
        np.testing.assert_allclose(w, 0.35, atol=1.0e-8)
