import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

from aigis.phase17.calibration import Calibrator, blend, labels, recipe, select
from aigis.phase17.rotation import Allocation
from aigis.phase17.slates import Slate, nominate, summarize
from research.phase17.nested import inner_rows, votes


class TestNominations(unittest.TestCase):
    def test_conflicting_arms_and_padding(self):
        n = 2637
        core = np.array([[5, 7, -1], [7, 3, 2]])
        a = np.tile(-np.arange(n, dtype=float), (2, 1))
        b = a[:, ::-1]
        mask = np.arange(n) != 0
        extra = nominate(core, mask, [a, b], 5)
        np.testing.assert_array_equal(extra[0], [1, 2636, 2, 2635, 3])
        np.testing.assert_array_equal(extra[1], [1, 2636, 4, 2635, 5])
        bad = b.copy()
        bad[1, 2] = np.nan
        with self.assertRaises(ValueError):
            nominate(core, mask, [a, bad])
        y = np.zeros((2, 6, n), "f")
        mix, feature, spread = summarize([y, y], mask)
        self.assertFalse(mix[:, 0].any())
        self.assertFalse(np.any(spread))
        np.testing.assert_allclose(mix.sum(1), 1.0, atol=1e-5)
        self.assertEqual(feature.shape, y.shape)

    def test_order_and_labels(self):
        slate = Slate(np.array([[1, 0, -1, 3], [2, 3, 0, -1]]), ("x",), None)
        records = np.array([[0, 2, 1, 1], [2, 0, 3, 1], [1, 1, 0, 0], [1, 0, 3, 1]])
        y, w = labels(slate, records, np.array([1, 0]), targets=4)
        self.assertEqual(y.sum(), 1)
        self.assertEqual(w.sum(), 1)
        self.assertTrue(y[0, 3] and w[0, 1])
        x = np.array([[3, 4, 9, 1], [4, 4, 1, 9]])
        z = np.array([[1, 0, 1, 3], [2, 2, 1, 0]])
        ids, indices, _ = select(slate.ids, x, z, 2)
        np.testing.assert_array_equal(ids, [[1, 0], [2, 3]])
        np.testing.assert_array_equal(indices, [[0, 1], [0, 1]])

    def test_complete_pairs(self):
        groups = np.repeat(np.arange(4), [4, 7, 8, 6])
        tasks = [Allocation.task(j) for j in [1, 2, 3, 4, 49, 50]]
        self.assertEqual(len({tuple(sorted(j.pair)) for j in tasks}), 6)
        for hold in range(4):
            refs = []
            for k, g, q in inner_rows(hold, groups):
                self.assertIn(k, votes(hold + 6))
                train, _stack, _test = tasks[k].roles(groups)
                self.assertNotIn(g, groups[train])
                self.assertNotIn(hold, groups[train])
                self.assertTrue(np.all(groups[q] == g))
                self.assertNotIn(hold, groups[q])
                refs.extend(q)
            np.testing.assert_array_equal(sorted(refs), np.flatnonzero(groups != hold))

    @unittest.skipUnless(importlib.util.find_spec("lightgbm"), "optional tree fits")
    def test_calibration_roundtrip(self):
        rng = np.random.default_rng(4)
        ids = np.tile(np.arange(14), (96, 1))
        ids[:, -1] = -1
        x = rng.normal(size=(*ids.shape, 4)).astype("f")
        cols = ("anchor", "order", "mol_corr", "graph_response")
        slate = Slate(ids, cols, x)
        active = x[:, :, 2] > 0.75
        weak = x[:, :, 2] < -0.3
        fit = Calibrator.fit(slate, active, weak, threads=1)
        raw = fit.score(slate, threads=1)
        with tempfile.TemporaryDirectory() as tmp:
            loc = Path(tmp) / "trained"
            fit.save(loc)
            loaded = Calibrator.load(loc)
            predicted = loaded.score(slate, threads=1)
            with self.assertRaises(FileExistsError):
                fit.save(loc)
        for key in raw:
            np.testing.assert_allclose(raw[key], predicted[key])
        self.assertEqual(
            set(raw), {"active", "weak", "rank", "residual", "observed", "conditional"}
        )
        e, f = blend(slate, predicted, *recipe("independent"))
        self.assertTrue((select(ids, e, f)[0] >= 0).all())
