"""Generated-data checks for risk budget."""

import unittest
from importlib.util import find_spec

if any(find_spec(k) is None for k in ["numpy"]):
    raise unittest.SkipTest("Optional numerical dependencies unavailable.")

import numpy as np

from aigis.phase17.ligands.assay.risk_budget import expected_evidence, rerank_pool


class Counterfactual(unittest.TestCase):
    def test_excess(self):
        m = np.array([[0.25, 0.64, 0.0]])
        r = np.array([[0.8, 1.0, 1.0]])
        a = np.array([[0.9, 0.1, 0.2]])
        b = np.array([[0.5, 0.5, 0.6]])
        q = expected_evidence(m, r, a, b)
        np.testing.assert_allclose(q["raw"] - q["support"], q["excess"])
        np.testing.assert_allclose(q["excess"], [[0.16, -0.32, 0.0]])
        np.testing.assert_allclose(q["untempered"], q["excess"] * np.sqrt(m))
        np.testing.assert_array_equal(expected_evidence(m, r, b, b)["excess"], 0.0)
        with self.assertRaises(ValueError):
            expected_evidence(m + 1.0, r, a, b)

    def test_replacement(self):
        p = np.array([[0.8, 0.7, 0.6, 0.5]])
        s = np.array([[0.9, 0.8, 0.7, 1.0]])
        held = np.array([[False, True, False, False]])
        before = np.array([[0, 1, 2]])
        shift = np.array([[-2.0, -3.0, 0.05, 0.3]])
        np.testing.assert_array_equal(
            rerank_pool(p, s, held, before, shift, 0.0), before
        )
        np.testing.assert_array_equal(
            rerank_pool(p, s, held, before, shift, 1.0), [[0, 3, 1]]
        )
        with self.assertRaises(ValueError):
            rerank_pool(p, s, ~held, before, shift, 1.0)
