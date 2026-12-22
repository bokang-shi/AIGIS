"""Score-only replay rejects modified files and libraries crossing held folds."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from research.phase17.review import checksum, ordered_digest, replay


class ReviewFiles(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.prior = np.tile(np.arange(10), (2, 1))
        ids = np.tile(np.arange(48), (2, 1))
        packet = dict(eligible=np.ones(48, bool), ids=ids, full_ids=ids, similarity=np.ones((2, 1)))
        for bank, names in {
            "adapted": "attention tail recall coverage weak_margin selectivity",
            "full": "set admission weak_margin selectivity distance",
            "fusion": "active observed response weak rank selective lower",
            "pairs": "first tail",
        }.items():
            for name in names.split():
                packet[bank + "_" + name] = np.zeros_like(ids, dtype="f")
        self.spec = dict(
            version=1, mode="independent", expected=ordered_digest(self.prior),
            scores=self.save("scores", **packet), orders=self.save("orders", prior=self.prior),
        )

    def save(self, label, **fields):
        f = self.folder / (label + ".npz")
        np.savez(f, **fields)
        return dict(file=f.name, sha256=checksum(f))

    def execute(self):
        index = self.folder / "index.json"
        index.write_text(json.dumps(self.spec), encoding="utf8")
        return replay(index)

    def test_unchanged_then_tampered(self):
        np.testing.assert_array_equal(self.execute(), self.prior)
        self.save("orders", prior=self.prior[:, ::-1])
        with self.assertRaisesRegex(ValueError, "validation"):
            self.execute()

    def test_admission_only_requires_explicit_boolean_and_keeps_the_leader(self):
        with np.load(self.folder / "scores.npz", allow_pickle=False) as archive:
            scores = dict(archive)
        scores["adapted_attention"][0, 1] = 11
        scores["full_set"][0, 1] = 2
        self.spec["scores"] = self.save("changed", **scores)
        self.spec["rerank"] = False
        np.testing.assert_array_equal(self.execute(), self.prior)
        self.spec["rerank"] = "false"
        with self.assertRaisesRegex(ValueError, "Boolean"):
            self.execute()
        self.spec["rerank"] = True
        with self.assertRaisesRegex(ValueError, "reference"):
            self.execute()
        del self.spec["expected"]
        self.assertEqual(self.execute()[0, 0], 1)

    def test_reject_outcomes_in_score_packet(self):
        with np.load(self.folder / "scores.npz", allow_pickle=False) as archive:
            scores = dict(archive)
        self.spec["scores"] = self.save("extra", **scores, outcomes=np.ones((2, 48)))
        with self.assertRaisesRegex(ValueError, "Unexpected score fields"):
            self.execute()

    def test_group_and_output_guards(self):
        self.spec.update(
            mode="joint",
            views=self.save("views", packed=np.ones((2, 5, 8), "u1"), graph=np.zeros((2, 3)),
                            language=np.zeros((2, 2)), fold=np.arange(2)),
            orders=self.save("joint", prior=self.prior, alternative=self.prior, groups=np.zeros(2, int)),
        )
        with self.assertRaisesRegex(ValueError, "crosses"):
            self.execute()
        self.spec["orders"] = self.save(
            "joint", prior=self.prior, alternative=self.prior, groups=np.arange(2)
        )
        np.testing.assert_array_equal(self.execute(), self.prior)
        self.spec["expected"] = "incorrect"
        with self.assertRaisesRegex(ValueError, "reference"):
            self.execute()
