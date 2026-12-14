"""Small numerical fixtures need no private data. Live checks require a supplied bundle."""

import contextlib
import csv
import io
import json
import os
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np

from aigis.cli import main
from aigis.transfer import TransferPredictor, verify_model
from aigis.transfer.resources import registry

EXAMPLE = "CC(=O)Oc1ccccc1C(=O)O"


class Interface(unittest.TestCase):
    def test_offline_registry_and_version_mismatch(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(main(["transfer", "list"]), 0)
        self.assertEqual(
            {r["bundle"] for r in json.loads(buf.getvalue())}, set(registry())
        )
        with (
            patch.dict(os.environ, {}, clear=True),
            self.assertRaisesRegex(ValueError, "AIGIS_TRANSFER_DIR"),
        ):
            verify_model()
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "settings.json").write_text("{}", encoding="utf8")
            with self.assertRaisesRegex(ValueError, "Unrecognised transfer"):
                verify_model(directory)

    def test_batch_export(self):
        obj = {
            "bundle": "fixture",
            "endpoint": "affinity",
            "targets": [
                {
                    "rank": 1,
                    "accession": "P12345",
                    "score": 1.0,
                    "strongest_link": None,
                    "evidence": {
                        "affinity": {
                            "positive": {
                                "ligands": 7,
                                "closest_id": "test",
                                "similarity": 0.61,
                            }
                        }
                    },
                }
            ],
        }
        with patch("aigis.transfer.cli.TransferPredictor") as model:
            model.return_value.predict_many.return_value = [obj]
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(
                    main(
                        [
                            "transfer",
                            "predict",
                            "--endpoint",
                            "affinity",
                            "--smiles",
                            EXAMPLE,
                            "--top-k",
                            "1",
                            "--format",
                            "csv",
                        ]
                    ),
                    0,
                )
            model.return_value.predict_many.assert_called_once_with(
                [EXAMPLE], top_k=1, endpoint="affinity"
            )
            (row,) = csv.DictReader(io.StringIO(output.getvalue()))
            self.assertEqual(row["affinity_positive_ligands"], "7")
            self.assertEqual(row["affinity_positive_closest_id"], "test")
            self.assertEqual(row["inhibition_weak_similarity"], "")
            self.assertEqual(row["link_symbol"], "")

    def test_endpoint_and_budget(self):
        predictor = TransferPredictor.__new__(TransferPredictor)
        predictor._model = type("Small", (), {"n": 11})()
        with self.assertRaisesRegex(ValueError, "endpoint"):
            predictor.predict("C", endpoint="unknown")
        for count in (0, True, 12):
            with self.assertRaisesRegex(ValueError, "top_k"):
                predictor.predict("C", endpoint="affinity", top_k=count)


@unittest.skipUnless(find_spec("scipy"), "requires transfer extra")
class Numerical(unittest.TestCase):
    def test_reduced_precision_rounding(self):
        from aigis.transfer._engine import _bf16

        raw = np.array(
            [1.0, 1.0 + 1.0 / 256, 1.0 + 3.0 / 256, -1.0 - 3.0 / 256, 0.0], dtype="f"
        )
        gold = np.array([1.0, 1.0, 1.0 + 1.0 / 64, -1.0 - 1.0 / 64, 0.0], dtype="f")
        np.testing.assert_array_equal(_bf16(raw), gold)

    def test_support_aggregation_and_absent_target(self):
        from aigis.transfer._engine import Lane

        bank = Lane(np.array([[0, 0], [1, 0], [2, 2]]), 3)
        s = np.array([0.5, 0.25, 0.125], dtype="f")
        sim = np.repeat(s[None], 5, axis=0)
        z = bank.summarize(sim, s, s)
        self.assertEqual(z.shape, (2, 10))
        self.assertAlmostEqual(z[0, 0], 0.5, places=4)
        self.assertAlmostEqual(
            z[0, 1], np.rint(45000 * (0.5**24 + 0.25**24) ** (1 / 24)) / 45000, places=6
        )
        self.assertAlmostEqual(z[1, 2], np.rint(23 * np.log(2)) / 23, places=6)
        self.assertEqual(
            bank.support(1, s, ["a", "b", "c"]),
            {"ligands": 0, "closest_id": None, "similarity": None},
        )
        self.assertEqual(bank.support(0, s, ["a", "b", "c"])["closest_id"], "a")

    def test_two_channels_have_distinct_roles(self):
        from aigis.transfer._engine import paired

        a = np.ones((7, 2, 10), "f") * 0.4
        i = a * 0.1
        forward, base = paired(a, i, True)
        reverse, _ = paired(i, a, False)
        self.assertEqual(forward.shape, (7, 161))
        self.assertEqual(base.shape, (7, 2))
        np.testing.assert_array_equal(forward[:, :70], reverse[:, 70:140])
        np.testing.assert_array_equal(forward[:, 140], np.ones(7))
        np.testing.assert_array_equal(forward[:, 141:], -reverse[:, 141:])

    def test_select_then_rank_deterministic(self):
        from aigis.transfer._engine import order

        score = np.array([8, 6, 4, 1])
        utility = np.array([0, 2, 2, 3])
        index = np.array([31, 91, 10, 16])
        np.testing.assert_array_equal(order(score, utility, index, 2), [2, 3])
        np.testing.assert_array_equal(order(score, utility, index, 3), [1, 2, 3])

    def test_adaptive_weak_cost(self):
        from aigis.transfer._engine import decision

        for logit, expected in [
            (-40.0, 1.35),
            (0.0, 0.85),
            (40.0, 0.85 * (0.5 / 0.9999) ** 0.5),
        ]:
            s = np.zeros((5, 3))
            s[:, 2] = logit
            _, u, c = decision(s, 0.85)
            self.assertAlmostEqual(c, expected, places=6)
            self.assertTrue(np.isfinite(u).all())

    def test_no_protein_links_agrees_with_messages_off(self):
        from aigis.transfer._engine import member

        rng = np.random.default_rng(101)
        shapes = {
            "code.0": (48, 161),
            "code.2": (48, 48),
            "both": (4, 48),
            "bypass": (48, 48),
            "mix.0": (48, 68),
            "mix.3": (3, 48),
        }
        w = {"temperature": np.ones(4, "f"), "strength": np.ones((5, 4), "f")}
        for k, shape in shapes.items():
            w[k + ".weight"] = rng.normal(size=shape).astype("f") * 0.05
            w[k + ".bias"] = np.zeros(shape[0], "f")
        y, d, senders, m = member(
            np.zeros((24, 161), "f"),
            np.zeros((24, 2), "f"),
            np.zeros((24, 24, 5), "f2"),
            w,
        )
        self.assertEqual(len(set(senders)), 16)
        self.assertTrue(np.all(m > 0))
        np.testing.assert_array_equal(y, d)


@unittest.skipUnless(
    os.environ.get("AIGIS_TEST_TRANSFER_DIR"), "requires separate local resources"
)
class Installed(unittest.TestCase):
    def test_live_both_endpoints(self):
        predictor = TransferPredictor(os.environ["AIGIS_TEST_TRANSFER_DIR"])
        for endpoint in ["affinity", "inhibition"]:
            result = predictor.predict(EXAMPLE, endpoint=endpoint)
            self.assertEqual(result["candidate_count"], 2637)
            self.assertEqual([d["rank"] for d in result["targets"]], list(range(1, 11)))
            self.assertEqual(len({d["accession"] for d in result["targets"]}), 10)
            self.assertEqual(result["endpoint"], endpoint)
            if result["bundle"] == "transfer-fused34-01":
                self.assertEqual(result["integration"], "support-weighted")
                self.assertEqual(result["weak_penalty"], 0.5)
                self.assertTrue(all(0 <= r["score"] <= 1 for r in result["targets"]))
            else:
                self.assertEqual(result["integration"], "paired evidence")

            self.assertEqual(
                result, predictor.predict_many([EXAMPLE], endpoint=endpoint)[0]
            )
            json.dumps(result, allow_nan=False)
            for r in result["targets"]:
                self.assertEqual(set(r["evidence"]), {"affinity", "inhibition"})
                self.assertTrue(r["rank_without_messages"] in (None, *range(1, 11)))
                if r["strongest_link"]:
                    self.assertNotEqual(
                        r["strongest_link"]["accession"], r["accession"]
                    )
        with self.assertRaisesRegex(ValueError, "Input 2"):
            predictor.predict_many([EXAMPLE, "C1"], endpoint="inhibition")
