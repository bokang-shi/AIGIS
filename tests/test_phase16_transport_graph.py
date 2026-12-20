"""Structural properties of the series update. Synthetic inputs only."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from aigis.phase16 import Transfer
from aigis.phase16.diffusion import Exchange, operators
from aigis.phase16.heads import EvidenceModel, pool_output
from aigis.phase16.historical import read_policy


def example(n=15):
    rng = np.random.default_rng(412)
    ix = np.arange(n)
    identity = ix.copy()
    if n >= 5:
        identity[2] = identity[1]
    fp = np.zeros((n, 5, 256), dtype="u1")
    fp[:, 0, 0] = identity
    sim = rng.random((n, n)).astype("f")
    sim[identity[:, None] == identity[None, :]] = -100.0
    j = np.argsort(-sim, 1).astype("i4")
    s = np.take_along_axis(sim, j, 1)
    j[s < 0] = -1
    c = rng.uniform(0.55, 0.89, size=s.shape).astype("f")
    core = np.repeat(np.arange(32, dtype="i2")[None, :], n, 0)
    x = rng.normal(size=(n, 32, 2)).astype("f")
    edge = {"component": c, "measure": (1.0 - c * 0.30).astype("f")}
    local = {"active": x[:, :, 0], "weak": x[:, :, 1]}
    return ((j, s), {"ids": core}, fp, core, x, local, edge), identity


class TestTransfer(unittest.TestCase):
    def test_paths_have_no_self_vote(self):
        items, iv = example()
        graph, *_, edge = items
        for cfg in (Transfer(), Transfer(horizon=24, sharpening="initial")):
            first, last, trust, gate = operators(
                graph, edge["component"], edge["measure"], iv, cfg
            )
            for kernel in (first, last):
                x = kernel.toarray()
                self.assertTrue(np.all(x[iv[:, None] == iv[None, :]] == 0.0))
                np.testing.assert_allclose(x.sum(1), 1.0, atol=1e-6)
            self.assertTrue(np.all(trust <= 1.00001))
            self.assertTrue(np.all(gate <= 1.00001))

    def test_weak_marginal_reverses_response_term(self):
        items, _ = example()
        ids = items[3]
        delta = Exchange(*items, Transfer(response=0.0)).update(slice(None), ids)
        signed = Exchange(*items, Transfer()).update(slice(None), ids)
        items[5]["active"], items[5]["weak"] = items[5]["weak"], items[5]["active"]
        reverse = Exchange(*items, Transfer()).update(slice(None), ids)
        np.testing.assert_allclose(signed + reverse, 2.0 * delta, atol=1e-6)
        self.assertTrue(np.any(np.abs(signed - delta) > 0.02))

    def test_one_or_two_molecules_have_no_long_paths(self):
        for n in (1, 2):
            x, _ = example(n)
            v = Exchange(*x, Transfer()).update(slice(None), x[3])
            np.testing.assert_array_equal(v, np.zeros_like(v))

    def test_chunk_invariance(self):
        items, _ = example(41)
        mod = Exchange(*items, Transfer(confidence="dense"))
        ids = items[3]
        whole = mod.update(slice(None), ids)
        pieces = np.concatenate(
            [mod.update(slice(i, i + 5), ids[i : i + 5]) for i in range(0, len(ids), 5)]
        )
        np.testing.assert_allclose(whole, pieces, atol=1.0e-6)
        self.assertTrue(np.isfinite(whole).all())

    def test_reject_self_edges(self):
        items, _iv = example()
        items[0][0][0, 0] = 0
        with self.assertRaises(ValueError):
            Exchange(*items, Transfer())
        for bad in (
            {"horizon": 42},
            {"response": -1.0},
            {"response": float("nan")},
            {"confidence": "labels"},
        ):
            with self.assertRaises(ValueError):
                Transfer(**bad)

    def test_individual_with_history_uses_saved_scores(self):
        _, data, fp, ids, base, *_ = example()[0]
        v = np.tile(np.arange(46, dtype="i2"), (len(ids), 1))
        v[0, 40:] = -1
        logits = np.zeros((len(ids), 46, 2), "f")
        logits[:, :32] = base
        logits[:, 39, :] = 50.0
        logits[0, 42, :] = 90.0
        data.update(
            history_ids=v, history_logits=logits, history_response=logits[:, :, 0]
        )
        score = object.__new__(EvidenceModel)
        score.use_history = True
        sets = list(score.scores(data, fp, None, series=False, chunk_size=4))
        result = np.concatenate([pool_output(i, a)[0] for _, i, a, _ in sets])
        self.assertTrue(np.all(result[:, 0] == 39))
        self.assertTrue(np.all(result >= 0))
        with self.assertRaises(ValueError):
            next(score.scores({"ids": ids}, fp, None, series=False))

    def test_policy_version(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "choice.json"
            config = {
                "version": 1,
                "anchor": "specific_witness",
                "coeff": np.eye(2, 32).tolist(),
                "dose": 5.0,
            }
            p.write_text(json.dumps(config))
            self.assertEqual(read_policy(p)[1], 5.0)
            config["anchor"] = "base"
            p.write_text(json.dumps(config))
            with self.assertRaises(ValueError):
                read_policy(p)
