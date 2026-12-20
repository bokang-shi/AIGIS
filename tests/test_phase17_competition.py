"""Fixed-size set integration with held chemistry and measurement contrasts."""

import unittest
from importlib.util import find_spec
from types import SimpleNamespace

import numpy as np

from aigis.phase17.competition import columns, exchange, other_votes, project
from aigis.phase17.slates import Slate


class ChoiceTests(unittest.TestCase):
    def test_exchange(self):
        prior = np.arange(10)[None, :]
        scores = np.array([[-10, 0, 2, 3, 4, -2, -3, 9, 8, 7, 12, 10, 4.3, 0.0]])
        value = exchange(prior, scores, cost=0.46)
        self.assertEqual(value.tolist(), [[0, 1, 2, 3, 4, 10, 11, 7, 8, 9]])
        value = exchange(prior, scores, cost=0.25)
        self.assertEqual(value.tolist(), [[0, 1, 2, 3, 10, 11, 12, 7, 8, 9]])
        with self.assertRaises(ValueError):
            exchange(prior * 0, scores)
        with self.assertRaises(ValueError):
            exchange(prior, scores, protect=9)

    def test_challenge(self):
        names = (
            "nearest",
            "simG",
            "simW",
            "count_pos",
            "distant_neg",
            "local_pos",
            "distant_pos",
            "initial",
            "prior",
        )
        s = Slate(
            np.tile(np.arange(72), (2, 1)),
            names,
            np.zeros((2, 72, len(names)), dtype="f"),
        )
        s.field("prior")[:, :] = -np.arange(72)
        v = np.zeros((2, 72), "f")
        votes = {"multiview": (v + 1, v + 2)}
        requested = [
            "incumbent",
            "display",
            "propensity",
            "m_same",
            "m_multiview_contrast",
            "initial",
        ]
        pos, x = columns(s, np.array([0.4, 0.24]), votes, (v, v), requested)
        np.testing.assert_allclose(x["m_multiview_contrast"], 0.0)
        np.testing.assert_allclose(x["propensity"][1], 0.24)
        self.assertEqual(pos[0, :22].tolist(), list(range(22)))
        self.assertEqual(pos[0, 22:].tolist(), list(range(46, 72)))
        heads = {
            k: v for k in ["active", "observed", "conditional", "residual", "rank"]
        }
        a = np.ones_like(x["initial"])
        elev = a.copy()
        elev[0, 25] += 4.0
        d = project(s, heads, pos, (elev, a, a, a))
        np.testing.assert_allclose(d[0, 49], 0.36 * 4.0, atol=1.0e-6)
        np.testing.assert_allclose(d[1], 0.0, atol=1.0e-6)
        np.testing.assert_allclose(
            d, project(s, heads, pos, (elev + 4.0, a - 1, a + 10, a)), atol=2.0e-6
        )

    @unittest.skipUnless(find_spec("torch"), "extra molecular features")
    def test_neighbours(self):
        import torch
        from scipy.sparse import eye

        layers = [torch.eye(33) for _ in range(7)]
        reference = SimpleNamespace(
            pos=eye(33, format="csr"), neg=eye(33, format="csr") * 0
        )
        q = [t[1:2] for t in layers]
        result = other_votes(q, layers, reference, np.array([[1, 5]]))
        for key in ("chem", "select"):
            self.assertGreater(result[key][0][0, 0], result[key][0][0, 1])
            self.assertEqual(result[key][1].sum(), 0.0)
