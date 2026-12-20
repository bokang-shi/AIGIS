"""Generated-data checks for exchange fit."""

import unittest
from importlib.util import find_spec

if any(find_spec(k) is None for k in ["numpy", "scipy", "lightgbm"]):
    raise unittest.SkipTest("Optional numerical dependencies unavailable.")

import numpy as np

from aigis.phase17.ligands.challenger import Exchanges
from aigis.phase17.ligands.exchange_fit import VARIANTS, fit, predict


class ExchangeFitTests(unittest.TestCase):
    def test_detect_direction_and_independent_inference(self):
        rng = np.random.default_rng(713)
        n = 144
        x = rng.standard_normal((n, 17))
        y = (x > 0.9).astype(int)
        orig = np.broadcast_to(np.arange(10), (n, 10))
        entrant = np.broadcast_to(np.arange(10, 22), (n, 12))
        anchor = np.zeros_like(orig, bool)
        anchor[:, 7] = True
        group = Exchanges(orig, entrant, anchor)
        columns = {"weak": x + rng.standard_normal(x.shape) * 0.2, "m_head": x}
        rows = np.arange(108)
        test = np.arange(108, n)
        for name in VARIANTS:
            engine = fit(columns, rows, y, group.available, name, rounds=7)
            out = predict(engine, columns, test, name)
            self.assertGreater(out[y[test] == 1].mean(), out[y[test] == 0].mean() + 0.2)
            one = predict(engine, columns, test[4:5], name)
            np.testing.assert_allclose(one, out[4:5])
            if name == "chemistry":
                self.assertListEqual(engine.feature_name(), ["weak"])
        with self.assertRaises(ValueError):
            predict(engine, columns, test, "chemistry")
