"""Small checks on synthetic binary assay graphs."""

import importlib.util
import unittest

if any(importlib.util.find_spec(v) is None for v in ("scipy", "numpy")):
    raise unittest.SkipTest("NumPy and SciPy are required for cycle regression")

import numpy as np

from aigis.phase17.curvature.repetition import evaluate, fit_repeated, penalties
from aigis.phase17.cycles.model import CycleModel, Support


def graph():
    y = np.array([[1, 0, 1, -1], [0, 1, 0, 1], [1, 0, -1, 0], [0, 1, -1, -1]])
    a, b = np.where(y >= 0)
    z = y[a, b]
    alt = z.copy()
    subset = (a < 2) & (b < 2)
    alt[subset] = 1 - z[subset]
    support = Support.prepare(a, b, z)
    assert len(support.y) == len(z)
    return support, alt[:, None]


class RepeatedTest(unittest.TestCase):
    def test_repeated_opportunities(self):
        s, _ = graph()
        edges = set(zip(s.left, s.right))
        counts = [
            sum(
                (a, j) in edges and (i, b) in edges and a != i and j != b
                for i, j in edges
            )
            for a, b in zip(s.left, s.right)
        ]
        expected = np.sqrt(1.0 + np.array(counts))
        assert np.ptp(expected) > 0
        expected /= np.exp(np.log(expected).mean())
        for left, right in [(s.left, s.right), (s.right, s.left)]:
            np.testing.assert_allclose(penalties(2 * left + 11, right + 13), expected)
        with self.assertRaisesRegex(ValueError, "one row"):
            penalties([1, 1], [7, 7])

    def test_independent_solve_and_control(self):
        s, c = graph()
        rng = np.random.default_rng(782)
        A, B = [rng.normal(size=(4, 7)) for _ in range(2)]
        k, l = A @ A.T, B @ B.T
        q, p = [rng.normal(size=(7, 4)) for _ in range(2)]
        fit = fit_repeated(s, k, l)
        score = fit.evaluate(q, p, batch=1, controls=c)
        a, b = s.left, s.right
        incidence = np.hstack([np.eye(4)[a], np.eye(4)[b]])
        gram = k[np.ix_(a, a)] * l[np.ix_(b, b)]
        inv = np.linalg.inv(gram + 0.5 * np.diag(penalties(a, b)))
        h = inv @ incidence
        projected = inv - h @ np.linalg.pinv(incidence.T @ h) @ h.T
        qa = q - k.mean(axis=0)
        pb = p - l.mean(axis=0)
        W = (qa[:, a] * pb[:, b]) @ projected
        np.testing.assert_allclose(W @ incidence, 0.0, atol=1.0e-9)
        np.testing.assert_allclose(
            score.raw, W @ np.column_stack([s.y, c]), atol=3.0e-6
        )
        np.testing.assert_allclose(
            score.sensitivity, np.linalg.norm(W, axis=1), atol=3.0e-6
        )
        kwargs = {"ligand_kernel": k, "local_kernel": l, "receptor_kernel": l}

        def routed(section):
            return evaluate(
                a,
                b,
                s.y,
                c,
                **kwargs,
                ligand_query=q[section],
                local_query=p[section],
                receptor_query=p[section],
            ).routed

        np.testing.assert_allclose(
            routed(slice(None))[4], routed(slice(4, 5))[0], atol=3.0e-6
        )
        c[0, 0] = 1 - c[0, 0]
        with self.assertRaisesRegex(ValueError, "preserve"):
            routed(slice(None))

    def test_regular_array_matches_uniform(self):
        d, t = np.indices((4, 4)).reshape(2, -1)
        y = (d + t) % 2
        s = Support.prepare(d, t, y)
        v = np.eye(4)
        a = fit_repeated(s, v, v)
        b = CycleModel.fit(s, v, v)
        np.testing.assert_allclose(a.weights, b.weights, atol=1.0e-6)
