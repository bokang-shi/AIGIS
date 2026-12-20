"""Generated-data checks for anchor flow."""

import unittest
from importlib.util import find_spec

if any(find_spec(k) is None for k in ["numpy", "scipy"]):
    raise unittest.SkipTest("Optional numerical dependencies unavailable.")

import numpy as np
from scipy.sparse import csr_matrix

from aigis.phase17.ligands.anchor_flow import flow, posterior


class Posterior(unittest.TestCase):
    def test_one_em_step_and_fixed_point(self):
        prior = np.array([[0.5, 0.5]])
        e = np.array([[[1.0, 0.0], [0.0, 1.0]]])
        p = np.array([[0.8, 0.2]])
        bg = np.full_like(p, 0.25)
        r = posterior(prior, e, p, bg, strength=0.5, iterations=1)
        np.testing.assert_allclose(r, (p * (0.5 / 0.75) + 0.25) / (0.5 + 0.5 / 0.75))
        scores = []
        for k in range(15):
            w = posterior(prior, e, p, bg, strength=0.5, iterations=k)
            scores.append((p * np.log(bg + w) + 0.5 * prior * np.log(w / prior)).sum())
        self.assertGreaterEqual(np.min(np.diff(scores)), -1.0e-12)

    def test_unknown_anchor_and_bad_input(self):
        prior = np.array([[0.5, 0.3, 0.2]])
        e = np.zeros((1, 3, 2))
        p = np.ones((1, 2))
        np.testing.assert_allclose(prior, posterior(prior, e, p, p))
        with self.assertRaises(ValueError):
            posterior(prior, e, p, -p)

    def test_sparse_profile(self):
        r = csr_matrix(
            [[1.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]]
        )
        q = np.array([[0, 2, 1]])
        g = np.array([0, 1, 0])
        sim = np.array([[0.7, 0.69, 0.68]])
        f = np.array([[0.01, 0.95]])
        a, b, (s, i, t) = flow(r, g, q, sim, np.array([[0, 1]]), f)
        self.assertGreater(b[0, 1], a[0, 1])
        np.testing.assert_allclose(b.sum(1), 1.0)
        result = np.bincount(t, b[s, i])
        np.testing.assert_allclose(result, (b @ r[q.ravel()].toarray())[0])
        with self.assertRaises(ValueError):
            flow(r, g, q, sim, np.array([[1, 1]]), f)
