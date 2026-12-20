"""A complete new-molecule, new-protein CPU pass with random arrays."""

import importlib.util
import unittest

import numpy as np

has_torch = importlib.util.find_spec("torch") is not None
if has_torch:
    import torch

    from aigis.phase17.protein.candidate_order import observed_library
    from aigis.phase17.protein.external_candidates import UnseenCandidates
    from aigis.phase17.protein.external_ranking import ExternalRanking, RecipientBlock
    from aigis.phase17.protein.neighbour_field import DonorField
    from aigis.phase17.protein.pair_space import PairSpace
    from aigis.phase17.protein.rank_reference import NearestReference
    from aigis.phase17.protein.receptor_field import VIEWS
    from aigis.phase17.protein.transfer_gate import TransferGate
    from aigis.phase17.protein.unseen import ReceptorTransfer, SharedFit


@unittest.skipUnless(has_torch, "Requires PyTorch")
class ExternalTest(unittest.TestCase):
    def test_streaming_query(self):
        torch.manual_seed(432)
        r = np.random.default_rng(432)
        D, L = 17, 91
        hist = r.normal(size=(L, 384)).astype("f")
        raw = r.normal(size=(3, 384)).astype("f")
        moments = {
            "graph_mean": np.zeros(256, "f"),
            "graph_std": np.ones(256, "f"),
            "language_mean": np.zeros(128, "f"),
            "language_std": np.ones(128, "f"),
        }
        i = np.arange(L)
        d = i % D
        y = r.integers(0, 2, size=L)
        m = np.bincount(d)
        a = np.bincount(d, weights=y)
        x = r.normal(size=(D, 9))
        pair = SharedFit(
            PairSpace(384, 9, 32, 11),
            np.zeros(384),
            np.ones(384),
            np.zeros(9),
            np.ones(9),
        )
        rep = ReceptorTransfer([pair], DonorField(14), x, m, m, a, m - a)
        model = UnseenCandidates(
            rep, TransferGate(), observed_library(L, D, i, d, y), rep.protein(x)[:, 1]
        )
        inventory = NearestReference(L, D, i, d, y, i % 3)
        engine = ExternalRanking(model, inventory, moments)
        state = engine.prepare(raw, [hist[:27], hist[27:39], hist[39:]])
        direct = engine.prepare(raw, [hist])
        np.testing.assert_allclose(state.donors, direct.donors, atol=0.002)
        ref = r.normal(size=(13, 9))
        link = {k: r.uniform(0.05, 0.7, (13, D)) for k in VIEWS}
        domain = r.integers(0, 2, size=13).astype(bool)

        def block(start, stop):
            return RecipientBlock(
                ref[start:stop],
                {k: x[start:stop] for k, x in link.items()},
                domain[start:stop],
            )

        whole = next(iter(engine.score_blocks(state, [block(0, 13)])))
        full = whole["corrected"]
        np.testing.assert_allclose(full, whole["local"] + 1.5 * whole["surprise"])
        order, values = engine.topk(
            state, (block(i, i + 2) for i in range(0, 13, 2)), k=5
        )
        np.testing.assert_array_equal(order, np.argsort(-full, axis=1)[:, :5])
        np.testing.assert_allclose(
            values, np.take_along_axis(full, order, 1), atol=1.0e-5
        )
        novel = RecipientBlock.sequence_only(ref[:2], link["seq"][:2], link["esm"][:2])
        j, scores = engine.topk(state, [novel])
        np.testing.assert_equal(j.shape, (3, 2))
        self.assertTrue(np.isfinite(scores).all())
        with self.assertRaises(ValueError):
            engine.prepare(raw, [hist[1:]])
        with self.assertRaises(ValueError):
            engine.topk(state, [])
