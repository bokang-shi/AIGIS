"""Synthetic Phase XV biological tests. No runtime archive, native build or GPU required."""

from importlib.util import find_spec
import unittest
from unittest.mock import patch

import numpy as np


HAVE_SCIPY = find_spec("scipy") is not None
if HAVE_SCIPY:
    from scipy.sparse import csr_matrix

    from aigis.phase15 import biology as bio
    from aigis.phase15.biology import _graph, _retrieval, _transfer
    from aigis.phase15.biology._resources import pack
    from aigis.phase15.biology.prepare import fit_conditional, fit_links, fit_profile
    from aigis.phase15.biology.protein import align_views, embedding_kernel
    from aigis.phase15.biology.select import alternatives, select_index


@unittest.skipUnless(HAVE_SCIPY, "Phase XV biological evidence needs scipy")
class BiologicalTransfer(unittest.TestCase):
    def test_signed_target_zero_and_conflict(self):
        p = csr_matrix([[0, 1, 0], [0, 0, 0], [1, 0, 0]])
        w = csr_matrix([[1, 0, 0], [0, 0, 0], [0, 0, 1]])
        ptr, keys = pack(p, w)
        np.testing.assert_array_equal(ptr, [0, 2, 2, 4])
        np.testing.assert_array_equal(keys, [1, -1, 0, -3])
        self.assertEqual((ptr.dtype, keys.dtype), (np.int32, np.int16))
        with self.assertRaises(ValueError):
            pack(p, p)

    def test_full_scan_block_merge_and_tied_second(self):
        rng = np.random.default_rng(14)
        query = rng.integers(0, 256, size=(3, 5, 256), dtype=np.uint8)
        query[1] = 0
        refs = np.concatenate([query, query, query[:1]])
        sizes = np.unpackbits(refs, axis=-1).sum(-1).astype("f")
        row = np.arange(len(refs))
        group = np.array([0, 2, 1, 0, 1, 3, 2])
        support = np.bincount(group).reshape(2, 2)
        args = None, sizes.T, row, group, support
        with (
            patch.object(_retrieval, "_panel", return_value=args),
            patch.object(
                _retrieval,
                "_gather",
                side_effect=lambda _, indices: refs[indices].view(np.uint64),
            ),
        ):
            a = bio.scan_targets(None, query, [10, 11], chunk=2)
            b = bio.scan_targets(None, query, [10, 11], chunk=7)
        for left, right in zip(a, b):
            np.testing.assert_array_equal(left, right)
        intersection = np.unpackbits(query[:, None] & refs[None, :], axis=-1).sum(-1)
        dice = 2 * intersection / np.maximum(1.0, sizes[None, :] + sizes[:3, None])
        for t in range(2):
            scores = dice[:, group == t].mean(-1)
            np.testing.assert_allclose(
                a[0][:, t, :2], np.sort(scores, axis=1)[:, ::-1], atol=2.0e-7
            )
            np.testing.assert_allclose(
                a[0][:, t, 2], dice[:, group == t, 0].max(1), atol=2.0e-7
            )
            np.testing.assert_allclose(
                a[1][:, t], dice[:, group == t + 2].mean(-1).max(1), atol=2.0e-7
            )
        self.assertEqual(a[0][0, 0, 1], 1.0)
        self.assertEqual(a[0][1, 0, 0], 0.0)

    def test_exclude_receiver_in_ridge_solve(self):
        x = np.random.default_rng(23).random((8, 4)).astype("f")
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        gram = x @ x.T
        np.fill_diagonal(gram, 1.0)
        h = _transfer.recipient_kernel(gram, 0.15, 1.1)
        for target in range(len(gram)):
            others = np.arange(len(gram)) != target
            reduced = gram[np.ix_(others, others)] + 0.15 * np.eye(others.sum())
            solution = np.linalg.solve(reduced, gram[others, target])
            np.testing.assert_allclose(
                h[others, target], solution.clip(0.0) ** 1.1, atol=2.0e-6
            )
            self.assertEqual(h[target, target], 0.0)

    def test_exclude_receiver_before_ranking_and_renormalisation(self):
        kernel = np.arange(25, dtype="f").reshape(5, 5) / 25.0
        np.fill_diagonal(kernel, 0.0)
        score = np.array([[1.0, 0.91, 0.76, 0.60, 0.50]], "f")
        counter = score[:, ::-1].copy()
        q, target = np.array([0]), np.array([0])

        def vote():
            return _transfer._votes(kernel, score, counter, q, target, 3, 4.0, -1.0)

        baseline = vote()
        score[0, 0], counter[0, 0] = 0.1, 0.1
        for old, new in zip(baseline, vote()):
            np.testing.assert_array_equal(old, new)
        weights = np.exp(4.0 * (score[0, 1:4] - score[0, 1]))
        weights -= weights[-1]
        weights /= weights.sum()
        self.assertAlmostEqual(
            float(baseline[0][0]), float(weights @ kernel[1:4, 0]), places=6
        )
        score[:] = 0.45
        self.assertEqual(vote()[0][0], 0.0)

    def test_nominations_exclude_both_experts_and_reserve_low_support(self):
        values = {"score": np.arange(90, dtype="f")[None, :]}
        values["specific_low"] = -values["score"]
        existing = np.arange(54, 90)[None, :]
        chosen = _graph._nominations(values, existing)
        np.testing.assert_array_equal(chosen, [[*range(53, 43, -1), 1, 0]])

    def test_sparse_nomination_alignment_and_rejection(self):
        rng = np.random.default_rng(8)
        raw = {"t": np.arange(30, dtype=np.int16)}
        for source in ("W", "C", "P23", "B", "-W", "-C", "-P23"):
            width = 1 if source.startswith("-") else 3
            raw[source] = rng.random((2, 30, width), dtype=np.float32)
            raw[source + "_support"] = np.ones(30, np.int32)
        q, t = np.array([0, 0, 1]), np.array([2, 5, 3])
        ids, fields = bio.compressed(raw, q, t)
        self.assertEqual(ids.shape, (2, 14))
        self.assertFalse(np.any(ids[q] == t[:, None]))
        self.assertTrue(all(v.shape == (31,) for v in fields.values()))
        with self.assertRaises(ValueError):
            bio.compressed(raw, q[::-1], t[::-1])

    def test_sparse_fit_uses_distinct_correlates(self):
        rng = np.random.default_rng(5)
        x = rng.random((100, 12), dtype=np.float32)
        y = rng.random((100, 20), dtype=np.float32)
        y[0, 3] = 1.0
        cfg, residual = fit_profile(x, y, np.ones(20, bool))
        self.assertEqual(cfg["beta"].shape, (15, 20))
        model = fit_conditional(residual, 4)
        self.assertFalse(np.any(model["sel"] == np.arange(20)[:, None]))
        self.assertTrue(np.all(model["scale0"] > 0.0))

    def test_broad_links_keep_direction(self):
        a = csr_matrix([[1, 1, 0], [1, 0, 1], [0, 0, 1], [0, 1, 1]])
        w = csr_matrix([[0, 0, 0], [0, 1, 0], [1, 0, 0], [1, 0, 0]])
        fit = fit_links(a, w)
        i, j = divmod(fit["e"], 3)
        self.assertFalse(np.any(i == j))
        self.assertEqual(fit["features"].shape, (6, 6))
        self.assertNotEqual(fit["features"][0, 2], fit["features"][2, 2])

    def test_global_receiver_reindex(self):
        ids = np.array([4, 0, 2])
        matrix = np.zeros((3, 6), dtype="f")
        matrix[1, 4] = 0.75
        fields = {k: matrix for k in _graph.RELATIONS}
        out = align_views(dict(idx=ids, **fields), ids)
        self.assertAlmostEqual(out["mf"][1, 0], 0.75)
        self.assertEqual(out["esm"].shape, (3, 3))
        with self.assertRaises(ValueError):
            align_views(dict(idx=ids[::-1], **fields), ids)

    def test_embedding_centre_includes_unscored_proteins(self):
        means = np.repeat(
            np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]])[:, None, :], 3, axis=1
        )
        np.testing.assert_array_equal(
            embedding_kernel(means, np.array([0, 1])), np.zeros((2, 2))
        )

    def test_selection_constraints_precede_maximisation(self):
        self.assertEqual(len(list(alternatives())), 3781)
        metrics = {
            key: np.zeros(3)
            for key in (
                "ap",
                "totalAP",
                "totalR",
                "totalH",
                "s",
                "pref",
                "w",
                "weak",
                "group_ap",
            )
        }
        metrics["ap"] = [0.0, 0.02, 0.10]
        metrics["weak"] = [0, 0, 1]
        self.assertEqual(select_index(metrics), 1)

    def test_offset_layout(self):
        offsets = np.arange(8).reshape(2, 4)
        a, b = bio.apply(np.array([0.2, 0.3]), np.array([1.0, 4.0]), offsets)
        np.testing.assert_allclose(a, [0.2, 4.3])
        np.testing.assert_allclose(b, [2.0, 9.0])
        with self.assertRaises(ValueError):
            bio.apply(a, b[:1], offsets)


if __name__ == "__main__":
    unittest.main()
