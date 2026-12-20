"""Generated-data checks for cardinality fit."""

import unittest
from importlib.util import find_spec

if any(find_spec(k) is None for k in ["numpy", "lightgbm", "scipy"]):
    raise unittest.SkipTest("Optional numerical dependencies unavailable.")

import numpy as np

from aigis.phase17.ligands.cardinality_fit import fit
from aigis.phase17.ligands.exchange_fit import fit as original
from aigis.phase17.ligands.exchange_fit import predict


class Balance(unittest.TestCase):
    def test_mode_and_parity(self):
        rng = np.random.default_rng(422)
        x = {"score": rng.normal(size=(400, 8))}
        n = rng.integers(1, 6, size=(400, 1))
        y = (
            np.argsort(
                np.argsort(-x["score"] + rng.normal(size=(400, 8)), axis=1), axis=1
            )
            < n
        )
        rows = np.arange(len(y))
        ref = original(x, rows, y, np.ones_like(y, bool), "conditioned", rounds=8)
        unweighted = fit(x, rows, y, rounds=8)
        balanced = fit(x, rows, y, rounds=8, macro=True)

        def run(model):
            return predict(model, x, rows, "conditioned")

        np.testing.assert_allclose(run(ref), run(unweighted))
        self.assertGreater(np.linalg.norm(run(unweighted) - run(balanced)), 1.0e-6)
        self.assertGreater(float(run(balanced)[y].mean()), 0.0)
