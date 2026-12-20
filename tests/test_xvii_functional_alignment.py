"""Array-level checks for transfer to receivers with no measured labels."""

import importlib.util
import unittest

import numpy as np

has_scipy = importlib.util.find_spec("scipy") is not None
if has_scipy:
    from aigis.phase17.protein.functional_alignment import (
        VIEWS,
        ReferenceScale,
        alignment_target,
        conditional_vote,
        matrices,
        projection,
        prototypes,
        regression,
        strongest,
    )
    from aigis.phase17.protein.functional_links import donor_links, term_coverage


@unittest.skipUnless(has_scipy, "SciPy required")
class TestFunctionalAlignment(unittest.TestCase):
    def test_prototype_and_column_order(self):
        x = np.eye(3, dtype=np.float32)
        code = prototypes(x, [0, 1, 2], [0, 0, 1], [1, 0, 1], [7, 7, 5], [0, 0, 1], 2)
        np.testing.assert_allclose(
            code, [[2 / np.sqrt(5), 1 / np.sqrt(5), 0.0], [0.0, 0.0, 1.0]]
        )
        with self.assertRaises(ValueError):
            prototypes(x, [0], [0], [-1], [0], [0], 1)

    def test_reference_conditioning(self):
        identity = np.eye(2, dtype=np.float32)
        z = alignment_target(identity, identity, identity, [[0.0, 2.0], [3.0, 0.0]])
        np.testing.assert_allclose(z, [[-1.0, 1.0], [1.0, -1.0]])
        with self.assertRaises(ValueError):
            alignment_target(identity, identity, identity, [[0.0, 0.0]])

    def test_member_independence_and_leave_one_out(self):
        rng = np.random.default_rng(437)
        heads = np.eye(7, dtype=np.float32)
        a = {k: rng.uniform(0.0, 0.5, (5, 7)) for k in VIEWS}
        m, y = np.arange(7) + 1, np.arange(7)
        x, summary = matrices(a, heads, m, y)
        self.assertEqual(x.shape, (5, 7, 35))
        self.assertEqual(summary.shape, (5, 80))
        # Every donor is orthogonal to its neighbours. The leave-one-out
        # value must be zero even for the highest-weight donor.
        np.testing.assert_allclose(x[:, :, 2], 0.0, atol=1.0e-5)
        sub = {k: v[2:3] for k, v in a.items()}
        single = matrices(sub, heads, m, y)
        np.testing.assert_allclose(single[0], x[2:3], atol=2.0e-6)
        np.testing.assert_allclose(single[1], summary[2:3], atol=2.0e-6)
        b, intercept = regression(x.reshape(-1, 35), np.linspace(-1.0, 1.0, 35))
        self.assertTrue(np.isfinite(intercept))
        p = projection(x, b)
        self.assertEqual(p.shape, (5, 7))
        np.testing.assert_allclose(p.sum(1), 0.0, atol=5.0e-7)
        np.testing.assert_allclose(projection(single[0], b), p[2:3], atol=2.0e-6)

    def test_recipient_order(self):
        d = np.eye(3, dtype=np.float32)
        scale = ReferenceScale.fit(d, 0.5 * d, [0, 1, 2])
        head, prior = scale.compile(0.5 * d, [0, 1, 2])
        np.testing.assert_allclose(head, 0.55 * d)
        h, b = scale.compile(0.5 * d[:1], [0])
        np.testing.assert_allclose(h, head[:1])
        np.testing.assert_allclose(b, prior[:1])

    def test_ordinal_response(self):
        prob = np.array([[0.25, 0.75, 0.0], [0.0, 0.2, 0.8]], dtype=np.float32)
        a = strongest(prob - 1.0 / 3.0, width=2)
        x = np.array([[2.0, -1.0, 0.0], [0.0, 1.0, -1.0]])
        actual = conditional_vote(a, x, beta=0.5)
        expected = 2.0 * np.log(np.exp(x / 2.0) @ prob.T)
        np.testing.assert_allclose(actual, expected, atol=5.0e-7)
        np.testing.assert_allclose(
            conditional_vote(a, x, beta=0.0), x @ prob.T, atol=5.0e-7
        )
        with self.assertRaises(ValueError):
            conditional_vote(prob * 2.0, x)

    def test_ancestry(self):
        terms = term_coverage(
            [0, 1, 2], [0, 1, 4], 3, 5, [[0, 2], [1, 2], [2, 3]], propagation=0.8
        )
        np.testing.assert_allclose(terms.toarray()[0], [1.0, 0.0, 0.8, 0.64, 0.0])
        # A term unseen in every donor cannot change the scores.
        np.testing.assert_allclose(donor_links(terms[:2], terms[2:]), 0.0)
