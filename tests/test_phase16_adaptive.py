"""Tests for model selection between independent and unlabelled series predictions."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from aigis.phase16 import selection
from aigis.phase16.adaptive import Proposal
from aigis.phase16.profiles import comparison_inputs


def panel():
    rng = np.random.default_rng(38)
    ids = np.tile(np.arange(46), (5, 1))
    ids[1, 37:] = -1
    logits = rng.normal(size=(5, 46, 2)).astype("f")
    logits[ids < 0] = -100.0
    z = {
        "ids": ids[:, :32],
        "history_ids": ids,
        "history_logits": logits,
        "dist": rng.random((5, 4)).astype("f"),
        **{
            k: rng.normal(size=(5, 32)).astype("f")
            for k in ("prior", "initial", "record", "measured")
        },
    }
    j = np.full((5, 48), -1, "i4")
    j[:4, :2] = np.array([[2, 1], [2, 3], [0, 3], [1, 0]])
    s = np.where(j >= 0, 0.61, -100.0).astype("f")
    order = np.empty((5, 4, 10), dtype="i4")
    for idx in range(4):
        order[:, idx] = np.arange(10) + idx
    return z, (j, s), order


class AdaptiveTests(unittest.TestCase):
    def test_margins(self):
        support = np.array(
            [[1.0, 0.8, -0.3, 0.1], [0.4, 0.1, 0.5, 0.3], [0.3, 0.2, 0.1, 0.5]]
        )
        margins = np.stack(
            [support[:, j] - support[:, i] for i, j in selection.CONTRASTS], 1
        )
        for rule in ("regret", "consensus", "against"):
            np.testing.assert_array_equal(selection.decision(margins, rule), [0, 2, 3])
        with self.assertRaises(ValueError):
            selection.decision(margins[:, :5])
        with self.assertRaises(ValueError):
            selection.decision(margins, "unknown")
        with self.assertRaises(ValueError):
            selection.decision(margins * np.nan)

    def test_permutation(self):
        z, graph, orders = panel()
        initial = list(comparison_inputs(z, graph, orders))
        self.assertEqual([r[0] for r in initial], list(selection.CONTRASTS))
        perm = np.random.default_rng(28).permutation(2637)

        def f(t):
            return np.where(t < 0, -1, perm[t])

        x = {**z, "history_ids": f(z["history_ids"]), "ids": f(z["ids"])}
        changed = list(comparison_inputs(x, graph, f(orders)))
        for (pair, names, vals), (p, n, v) in zip(initial, changed, strict=True):
            self.assertEqual((pair, names), (p, n))
            self.assertEqual(vals.shape, (5, 94))
            self.assertTrue(np.isfinite(vals).all())
            np.testing.assert_allclose(vals, v, atol=1.0e-6)
        orders[1, 2, 3] = orders[1, 2, 0]
        with self.assertRaises(ValueError):
            list(comparison_inputs(z, graph, orders))

    def test_estimator(self):
        z, graph, orders = panel()
        _, names, x = next(comparison_inputs(z, graph, orders))
        raw = np.tile(x, (128, 1))
        gain = np.tile([0.5, 1.0, 1.0, 1.0, -1.0], 128)
        src = np.repeat([0, 1], len(gain) // 2)
        tree = selection.fit_comparison(
            raw, gain, src, names=names, seed=5, threads=1, rounds=3
        )
        with self.assertRaises(ValueError):
            selection.fit_comparison(raw, gain * 0.0, src, names=names, seed=5)
        with TemporaryDirectory() as td:
            path = Path(td) / "readout"
            selection.write_selector(path, {p: [tree] for p in selection.CONTRASTS})
            s = selection.Selector(path, threads=1)
            choice = s(z, graph, orders)
            self.assertEqual(choice[-1], 0)
            same = np.repeat(orders[:, :1], 4, axis=1)
            np.testing.assert_array_equal(s.margins(z, graph, same), np.zeros((5, 6)))
            (path / "contrast_01_0.lgb").write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "Damaged"):
                selection.Selector(path)

    def test_alignment(self):
        z, _, _ = panel()
        ids, logits = z["history_ids"], z["history_logits"]
        p = Proposal.build(ids, logits, 5.0)
        np.testing.assert_array_equal(p.count, [46, 37, 46, 46, 46])
        np.testing.assert_array_equal(
            p.logits, logits[np.arange(5)[:, None], p.targets]
        )
        self.assertTrue((np.diff(p.logits[:, :, 1], axis=1) <= 0).all())


class BackgroundTests(unittest.TestCase):
    def test_identical_neighbours_cancel_and_isolates_are_safe(self):
        from types import SimpleNamespace

        from aigis.phase16.centred import Background
        from scipy.sparse import csr_matrix

        adj = np.array([[1, 2], [2, 0], [0, 1], [-1, -1]])
        sim = np.ones_like(adj, dtype="f")
        b = Background((adj, sim))
        m = csr_matrix(
            np.array([[0.5, 0.5], [0.9, 0.1], [0.1, 0.9], [0.6, 0.4]], dtype="f")
        )
        conf = np.ones(len(adj), dtype="f")
        ex = SimpleNamespace(
            direct=b.sharp,
            long=b.sharp,
            trust=conf,
            support=conf,
            coverage=conf,
            scores=[m, m],
            marginals=[m, m],
            mass=45.0,
        )
        ids = np.tile(np.array([0, 1, -1]), (4, 1))
        for a in b.corrections(ex, slice(None), ids):
            np.testing.assert_allclose(a, 0.0, atol=3e-6)
        ex.long = csr_matrix(
            [[0, 1.0, 0, 0], [0, 0, 1.0, 0], [1.0, 0, 0, 0], [0, 0, 0, 0]], dtype="f"
        )
        close, mixed, delta = b.terms(ex, slice(None), ids)
        self.assertGreater(close[0, 0, 0], 0.0)
        self.assertLess(close[0, 1, 0], 0.0)
        np.testing.assert_array_equal(delta, 0.0)
        np.testing.assert_array_equal(close[:, 2, :], 0.0)
        np.testing.assert_array_equal(close[-1], 0.0)
        np.testing.assert_allclose(mixed, close, atol=1e-6)
        block = b.corrections(ex, slice(1, 3), ids[1:3])
        for name, x in enumerate(b.corrections(ex, slice(None), ids)):
            np.testing.assert_allclose(block[name], x[1:3])
