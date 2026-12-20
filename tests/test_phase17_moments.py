"""Checks for graph leverage and calibration using only synthetic data."""

import unittest
from importlib.util import find_spec

if find_spec("scipy") is None:
    raise unittest.SkipTest("Requires scipy")
else:
    import numpy as np

    from aigis.phase17.curvature.moments import FixedMoments, analytic
    from aigis.phase17.cycles.circulation import basis, oriented, solve


class TestMoments(unittest.TestCase):
    def test_explicit_projector_with_two_components(self):
        d, t = np.indices((7, 4)).reshape(2, -1)
        active = ((d + 2 * t) % 7 < 3).astype(int)
        d, t, w = oriented(np.r_[d, d + 7], np.r_[t, t + 4], np.tile(active, 2))
        d, t, y = d[w], t[w], np.tile(active, 2)[w]
        estimate = FixedMoments(d, t, y)
        eye = np.eye(int(t.max()) + 1)
        design = eye[d] + eye[t]
        inverse = np.linalg.pinv(design.T @ (design * estimate.w[:, None]))
        projection = design @ inverse @ design.T
        np.testing.assert_allclose(
            estimate.leverage, np.diag(projection) * estimate.w, atol=1e-9
        )
        self.assertAlmostEqual(estimate.leverage.sum(), estimate.rank)
        q = np.random.default_rng(17).normal(size=(len(y), 9))
        residual = q - projection @ (q * estimate.w[:, None])
        np.testing.assert_allclose(estimate.project(q), residual, atol=1.0e-8)
        expected = (residual**2).T @ (estimate.w / (1.0 - estimate.leverage))
        np.testing.assert_allclose(
            estimate.evaluate(q)["hc2"] ** 2, expected, atol=1.0e-8
        )

    def test_switch_parity(self):
        rng = np.random.default_rng(63)
        d, t = np.indices((8, 5)).reshape(2, -1)
        outcome = ((d + t) % 5 < 2).astype(int)
        kwargs = {}
        for key, n in [("ligand", 8), ("local", 5), ("receptor", 5)]:
            v = rng.normal(size=(n, 7))
            v /= np.linalg.norm(v, axis=1, keepdims=True)
            kwargs[key + "_kernel"] = v @ v.T
            kwargs[key + "_query"] = rng.normal(size=(6, 7)) @ v.T
        score = analytic(d, t, outcome, batch=2, **kwargs)
        flip = analytic(d, t, 1 - outcome, batch=6, **kwargs)
        np.testing.assert_allclose(score.score, -flip.score, atol=1.0e-7)
        np.testing.assert_allclose(score.sd, flip.sd, atol=1.0e-7)
        a, b, keep = oriented(d, t, outcome)
        self.assertTrue(keep.all())
        gram = np.ones((len(d), len(d)))
        query = np.ones((6, len(d)))
        for name, idx in (("ligand", d), ("local", t)):
            K = kwargs[name + "_kernel"]
            U = kwargs[name + "_query"] - K.mean(0)
            gram *= K[np.ix_(idx, idx)]
            query *= (U - U.mean(1, keepdims=True))[:, idx]
        pred, sd, _ = solve(basis(a, b), gram, query, outcome)
        np.testing.assert_allclose(score.uniform, pred[:, 0] / sd, atol=1.0e-7)
        one = {k: v[:1] if k.endswith("query") else v for k, v in kwargs.items()}
        result = analytic(d, t, outcome, **one)
        np.testing.assert_allclose(score.score[:1], result.score, atol=1.0e-7)
