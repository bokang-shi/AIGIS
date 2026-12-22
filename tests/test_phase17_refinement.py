"""Small, outcome-free examples for the optional final review."""

from dataclasses import replace
from importlib.util import find_spec
from types import SimpleNamespace
import unittest

import numpy as np

from aigis.phase17.refinement import Evidence, _library_support, _review, _rerank


def panel(n=1):
    def fields(names):
        return {name: np.zeros((n, 48), "f") for name in names.split()}

    ids = np.tile(np.arange(48), (n, 1))
    return dict(
        eligible=np.ones(60, bool), ids=ids, full_ids=ids[:, ::-1].copy(),
        adapted=fields("tail recall coverage attention weak_margin selectivity"),
        full=fields("admission set weak_margin selectivity distance"),
        fusion=fields("weak rank active observed response selective lower"),
        pairs=fields("first tail"), similarity=np.full((n, 1), 0.5),
    )


class RefinementTests(unittest.TestCase):
    def test_identity_and_stable_ranks(self):
        prior = np.arange(10)[None, :]
        e = Evidence.from_scores(**panel())
        np.testing.assert_array_equal(e.independent(prior), prior)
        absent = prior + 49
        np.testing.assert_array_equal(e.independent(absent), absent)
        with self.assertRaises(ValueError):
            e.independent(prior * 0)
        with self.assertRaises(ValueError):
            e.independent(prior.astype("f"))
        with self.assertRaises(ValueError):
            e.independent(prior + 60)

    def test_match_ids_before_blending_and_preserve_unscored_slots(self):
        inputs = panel()
        inputs["full"]["set"][0, -2] = 2
        inputs["adapted"]["attention"][0, 1] = 11
        e = Evidence.from_scores(**inputs)
        self.assertAlmostEqual(float(e.dual[0, 1]), 0.67 * 2 + 0.33 * 11, places=5)
        prior = np.arange(10)[None, :]
        self.assertEqual(e.independent(prior)[0, 0], 1)
        np.testing.assert_array_equal(e.independent(prior, rerank=False)[:, :5], prior[:, :5])
        with self.assertRaises(ValueError):
            e.independent(prior, rerank="false")
        inputs["full_ids"][0, -2] = 51
        e = Evidence.from_scores(**inputs)
        self.assertEqual(float(e.dual[0, 1]), 11)
        self.assertEqual(e.independent(prior)[0, 0], 0)
        order = np.array([[54, 1, 2, 52, 4, 5, 6, 7, 8, 9]])
        u = np.zeros((1, 48))
        u[0, 2] = 7
        out = _rerank(order, inputs["ids"], u, 0.1)
        self.assertEqual(out[0, :4].tolist(), [54, 2, 1, 52])

    def test_invalid_inputs(self):
        for key, value in [
            ("ids", np.zeros((1, 48), int)), ("full_ids", np.arange(48)[None, :] - 1),
            ("eligible", np.arange(60) != 3), ("similarity", [[np.nan]]),
            ("similarity", np.zeros((1, 2))), ("eligible", np.zeros(60)),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                Evidence.from_scores(**dict(panel(), **{key: value}))

    def test_top_five_and_two_exchange_limit(self):
        prior = np.arange(10)[None, :]
        ids = panel()["ids"]
        value = np.zeros((1, 48))
        value[0, :5] = -100
        value[0, 10:13] = [3, 4, 5]
        new = _review(prior, ids, value, (value,) * 4, margin=0.75, votes=3)
        self.assertEqual(new.tolist(), [[0, 1, 2, 3, 4, 12, 11, 7, 8, 9]])
        np.testing.assert_array_equal(prior, np.arange(10)[None, :])
        # Even a valid second move cannot bypass a failed first move.
        veto = value.copy()
        veto[0, 12] = -3
        blocked = _review(prior, ids, value, (value, veto, veto, veto), margin=0.75, votes=3)
        np.testing.assert_array_equal(blocked, prior)

    def test_independent_batch_and_permutation_invariance(self):
        batch = panel(3)
        batch["full"]["set"][0, -2] = 2
        batch["adapted"]["attention"][0, 1] = 11
        prior = np.tile(np.arange(10), (3, 1))
        before = Evidence.from_scores(**batch).independent(prior)
        self.assertEqual(before[:, 0].tolist(), [1, 0, 0])
        batch["adapted"]["attention"][1] = -10
        batch["fusion"]["active"][1, 19] = 10
        after = Evidence.from_scores(**batch).independent(prior)
        np.testing.assert_array_equal(before[[0, 2]], after[[0, 2]])
        for value in batch.values():
            if isinstance(value, dict):
                for k in value:
                    value[k] = value[k][::-1]
        reversed_out = Evidence.from_scores(**batch).independent(prior)
        np.testing.assert_array_equal(reversed_out, after[::-1])

    def test_library_isolation_duplicates_and_singletons(self):
        evidence = Evidence.from_scores(**panel(4))
        fp = np.full((4, 5, 2), 15, dtype=np.uint8)
        fp[1, 0, 0] = 14
        fp[3, 0, 0] = 13
        x = np.zeros((4, 3))
        groups = np.array([0, 0, 0, 1])
        votes, _ = _library_support(evidence, groups, fp, x, x)
        self.assertTrue((votes[:3] > 0).all())
        self.assertFalse(votes[3].any())
        fp[1] = fp[0]
        votes, _ = _library_support(evidence, groups, fp, x, x)
        self.assertFalse(votes.any())
        with self.assertRaises(ValueError):
            _library_support(evidence, groups[:-1], fp, x, x)
        with self.assertRaises(ValueError):
            _library_support(evidence, groups, fp, x[:2], x)

    def test_joint_requires_reduced_weak_margin(self):
        e = Evidence.from_scores(**panel())
        value = np.zeros((1, 48), "f")
        value[0, 12] = 3
        e = replace(e, collaborative=value, recovery=value, front=value)
        prior = np.arange(10)[None, :]
        kwargs = dict(groups=[1], packed=np.zeros((1, 5, 1), "u1"),
                      graph=np.zeros((1, 1)), language=np.zeros((1, 1)))
        np.testing.assert_array_equal(e.joint(prior, prior, **kwargs), prior)
        result = replace(e, risk=-value).joint(prior, prior, **kwargs)
        self.assertEqual(result[0, 5], 12)
        np.testing.assert_array_equal(result[:, :5], prior[:, :5])

    @unittest.skipUnless(find_spec("torch") and find_spec("lightgbm"), "Full research dependencies")
    def test_slot_provenance(self):
        from aigis.phase17.panel_review import _restore

        slate = SimpleNamespace(ids=np.arange(15)[None, :], valid=np.ones((1, 15), bool))
        before = np.arange(10)[None, :]
        after = before.copy()
        after[0, -1] = 12
        value = _restore(slate, after, before, slate.ids * 2, slate.ids * 3)
        self.assertEqual(value.entry[0, -1], 24)
        self.assertEqual(value.priority[0, -1], 36)
        self.assertEqual(value.admission_slots[0, -1], 12)
        slate.valid[0, 12] = False
        with self.assertRaises(ValueError):
            _restore(slate, after, before, slate.ids, slate.ids)


if __name__ == "__main__":
    unittest.main()
