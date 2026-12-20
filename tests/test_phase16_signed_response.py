import unittest

import numpy as np
from aigis.phase16.signed_response import features, fit, signed_gradients


class PosteriorResponse(unittest.TestCase):
    def test_derivative(self):
        weight = np.array([[0.8, 0.2, -0.1, -0.4]])
        geom = np.array([[0.7, 0.2, 0.8, -0.5]])
        response = np.array([0.3, -0.6, -0.4, 0.5])
        counts = np.ones((4, 2))
        slopes = signed_gradients(weight, geom, geom, geom, response, counts)["d"]

        def perturb(strength):
            out = 0.0
            for positive in (True, False):
                use = weight[0] > 0.0 if positive else weight[0] < 0.0
                m = weight[0, use]
                new = m * np.exp(strength * geom[0, use])
                out += m.sum() * (new @ response[use]) / new.sum()
            return out

        h = 1.0e-5
        self.assertAlmostEqual(
            (perturb(h) - perturb(-h)) / (2 * h), slopes[0], places=9
        )

    def test_compact(self):
        protein_id = np.tile(np.arange(4), 5)
        ligand_id = np.repeat(np.arange(5), 4)
        y = (protein_id + ligand_id) % 2
        n = len(y)
        eye_d = np.eye(5)
        eye_t = np.eye(4)
        rng = np.random.default_rng(95)
        dc = rng.random((n, 5))
        tc = rng.random((n, 4))
        u = np.arange(n) * 0.001
        params = {"reference_aux": {"both": u}, "query_aux": {"both": u}}
        args = (
            ligand_id,
            protein_id,
            y,
            [0, 0, 1, 2, 3],
            [0, 1, 1, 2],
            eye_d,
            eye_t,
            dc,
            tc,
            dc,
        )
        a = features(*args, batch=1, **params)
        b = features(*args, batch=13, **params)
        for key, value in a.items():
            np.testing.assert_allclose(value, b[key], atol=1.0e-11)
        # Exercise optimisation on artificial vectors. Real training rows must
        # instead come from doubly held inner cells as described in the guide.
        for adaptive in [False, True]:
            ranker = fit(a, y, ligand_id, protein_id, np.zeros(n), adaptive=adaptive)
            full = ranker.predict(a)
            np.testing.assert_allclose(ranker.predict(b), full, atol=1.0e-10)
            np.testing.assert_allclose(
                ranker.predict({k: v[:1] for k, v in a.items()}), full[:1], atol=1.0e-10
            )
            baseline = np.ones(n)
            np.testing.assert_allclose(
                ranker.predict(b, baseline) - ranker.predict(b, 2 * baseline), -baseline
            )
            self.assertTrue(np.isfinite(full).all())

    def test_validation(self):
        with self.assertRaises(ValueError):
            signed_gradients([[0.5]], [[0.1]], [[0.1]], [[0.1]], [0.2], [1.0])
        with self.assertRaises(ValueError):
            fit({"score": [1.0, 2.0]}, [0, 2], [0, 1], [0, 1], [0, 0])


if __name__ == "__main__":
    unittest.main()
