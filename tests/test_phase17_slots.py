"""Support-conditioned ordering and shortlist tests with generated examples."""

import unittest

import numpy as np

from aigis.phase17.slates import Slate
from aigis.phase17.slots import priority_pools, top_rows, transport_order
from aigis.phase17.stacked import decide


class TestSlotTransport(unittest.TestCase):
    def test_discrete(self):
        g = np.array([0, 1, 2, 1, 2, 2])
        before = np.array([[3, 5, 0, 4], [5, 4, 2, 3]])
        w = np.array([[0, 3, 6, 1, 1, 2], [2, 0, 4, 5, 3, 1]])
        after = transport_order(before, g, priority_pools(w, g, 4))
        np.testing.assert_array_equal(after, [[1, 2, 0, 5], [2, 4, 5, 3]])
        np.testing.assert_array_equal(g[before], g[after])
        np.testing.assert_array_equal(
            top_rows(np.ones((4, 128)), 5), np.tile(np.arange(5), (4, 1))
        )
        bad = {1: np.array([[0], [0]])}
        with self.assertRaises(ValueError):
            transport_order(before, g, bad)

    def test_voting(self):
        col = ("anchor", "order")
        ids = np.tile(np.arange(16), (2, 1))
        rng = np.random.default_rng(651)
        x = rng.normal(size=(2, 16, 2))
        data = Slate(ids, col, x)
        raw = {
            k: rng.normal(size=(2, 16))
            for k in ("observed", "conditional", "active", "weak", "rank", "residual")
        }
        a = decide(data, raw, policy="wide")
        b = decide(data, raw, policy="wide", dose_solver=lambda t, s: t[:, ::-1])
        np.testing.assert_array_equal(b.before, a.ids)
        np.testing.assert_array_equal(a.ids, b.ids[:, ::-1])
        np.testing.assert_allclose(a.entry, b.entry[:, ::-1])
        with self.assertRaises(ValueError):
            decide(data, raw, policy="wide", dose_solver=lambda t, s: t + 30)
