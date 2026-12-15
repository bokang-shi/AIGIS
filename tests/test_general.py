"""Offline tests for the integrated route. No real model is needed for the unit tests."""

import csv
import io
import os
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import numpy as np
from rdkit import DataStructs

from aigis._general import IntegratedGeneral, combine, select
from aigis.cli import main
from aigis.predictor import TargetPredictor
from aigis.transfer._dice import DiceIndex


class EvidenceTests(unittest.TestCase):
    def inputs(self):
        # Two compact candidates, one previously unreachable protein with
        # evidence, and a stronger but unsupported prediction.
        scores = np.array([4, 3, 0, 0], "f")
        ranks = np.array([1, 2, 0, 0], "f")
        covered = ranks > 0
        evidence = np.array(
            [
                [[0.2, 0.1, 0.1, 0.6], [0.1, 0.1, 0.1, 0.6]],
                [[0.05, 0.05, 0.4, 0.5], [0.05, 0.05, 0.4, 0.5]],
            ],
            "f",
        )
        supported = np.ones((2, 4), bool)
        supported[:, 3] = False
        return [
            scores,
            ranks,
            covered,
            np.array([0.65], "f"),
            evidence,
            np.array([0.65, 0.65], "f"),
            supported,
            np.zeros(4),
            np.zeros(4),
        ]

    def test_admission_requires_support(self):
        args = self.inputs()
        a, b, leading = combine(*args)
        self.assertEqual(a[2], 0)
        self.assertTrue(leading[2])
        self.assertGreater(b[2], 0)
        self.assertEqual(b[3], 0)
        self.assertEqual(select(a + b, np.arange(4), 4).tolist(), [2, 0, 1])
        args[6][:, 2] = False
        c, d, _ = combine(*args)
        self.assertEqual(select(c + d, np.arange(4), 4).tolist(), [0, 1])

    def test_proximity_and_weak_penalty(self):
        args = self.inputs()
        direct, paired, _ = combine(*args)
        args[3][:] = 0.95
        c, d, _ = combine(*args)
        self.assertEqual(select(c + d, np.arange(4), 1)[0], 0)
        args[3][:] = 0.65
        args[4][1, 1, 2] = -0.1
        _, e, _ = combine(*args)
        self.assertLess(e[2], paired[2])
        args[1][1] = 4
        args[4][:, 1, 1] = -0.1
        old = combine(*args)[0]
        args[-1][:] = 0.9
        new = combine(*args)[0]
        self.assertLess(new[1], old[1])
        self.assertEqual(new[0], direct[0])

    def test_stable_order_no_padding(self):
        ids = np.array([10, 4, 3])
        self.assertEqual(select(np.array([4, 4, 0]), ids, 3).tolist(), [1, 0])
        self.assertFalse(len(select(np.zeros(3), ids, 3)))
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            select(np.array([1, np.nan, 2]), ids, 3)

    def test_alignment(self):
        from types import SimpleNamespace

        db = SimpleNamespace(
            global_index=np.array([1, 2]), accession=np.array(["A", "B"])
        )
        other = SimpleNamespace(
            global_index=db.global_index, accession=db.accession[::-1]
        )
        with self.assertRaisesRegex(ValueError, "indices"):
            IntegratedGeneral(
                SimpleNamespace(_model=SimpleNamespace(db=db)),
                SimpleNamespace(_model=other),
            )

    def test_exact_dice(self):
        rng = np.random.default_rng(303)
        ref = rng.integers(0, 256, (1027, 256), dtype=np.uint8)
        ref[0] = 0
        ref[-1] = 255
        bank = DiceIndex(ref)
        vectors = [DataStructs.CreateFromBinaryText(row.tobytes()) for row in ref]
        for query in (vectors[0], vectors[1], vectors[99], vectors[-1]):
            expected = np.asarray(DataStructs.BulkDiceSimilarity(query, vectors), "f")
            if not query.GetNumOnBits():
                expected[:] = 0
            np.testing.assert_array_equal(bank.scores(query), expected)

    def test_bf16_activation(self):
        from scipy.special import expit

        from aigis.transfer._precision import _bf16, _silu

        bits = np.arange(65536, dtype=np.uint32) << 16
        values = bits.view("f")
        for z in (values[np.isfinite(values)], np.array([-0.0123, 1.03167], "f")):
            np.testing.assert_array_equal(_silu(z), _bf16(z * expit(z)))


class RoutingTests(unittest.TestCase):
    def test_auto_and_compact(self):
        with (
            patch("aigis.predictor.CompactPredictor"),
            patch("aigis.predictor.TransferPredictor") as transfer,
            patch("aigis._general.IntegratedGeneral") as fused,
        ):
            paths = {"compact_dir": "compact", "transfer_dir": "paired"}
            transfer.return_value.info = {"bundle": "transfer-fused34-01"}
            model = TargetPredictor(**paths)
            self.assertEqual(model.general_mode, "integrated")
            model.predict_many(["CO", "CC"])
            fused.return_value.predict_many.assert_called_once_with(
                ["CO", "CC"], top_k=10
            )
            model.predict("CC", task="inhibition")
            model.transfer.predict.assert_called_once_with(
                "CC", top_k=10, endpoint="inhibition"
            )
            legacy = TargetPredictor(**paths, general_mode="compact")
            self.assertIs(legacy.general, legacy.compact)
            transfer.return_value.info = {"bundle": "transfer-paper-20261213"}
            previous = TargetPredictor(**paths)
            self.assertIs(previous.general, previous.compact)
            with self.assertRaisesRegex(ValueError, "transfer-fused"):
                TargetPredictor(**paths, general_mode="integrated")

    def test_cli_batch(self):
        with patch("aigis.predictor.TargetPredictor") as ctor:
            ctor.return_value.predict_many.return_value = [
                {
                    "bundle": "demo",
                    "integration": "integrated",
                    "targets": [
                        {
                            "rank": 1,
                            "symbol": "demo",
                            "compact_rank": None,
                            "paired_contribution": 1.0,
                            "evidence": {"inhibition": {"positive": {"ligands": 11}}},
                        }
                    ],
                }
                for _ in range(2)
            ]
            result = io.StringIO()
            with redirect_stdout(result):
                code = main(
                    [
                        "general",
                        "predict",
                        "--compact-dir",
                        "a",
                        "--transfer-dir",
                        "b",
                        "--smiles",
                        "CO",
                        "CC",
                        "--format",
                        "csv",
                    ]
                )
            self.assertEqual(code, 0)
            self.assertEqual(ctor.call_args.kwargs["general_mode"], "integrated")
            out = list(csv.DictReader(io.StringIO(result.getvalue())))
            self.assertEqual([r["id"] for r in out], ["1", "2"])
            self.assertEqual(out[0]["inhibition_positive_ligands"], "11")


@unittest.skipUnless(
    os.environ.get("AIGIS_TEST_MODEL_DIR")
    and os.environ.get("AIGIS_TEST_TRANSFER_DIR"),
    "requires two authorised bundles",
)
class InstalledTests(unittest.TestCase):
    def test_full_index(self):
        model = TargetPredictor(
            compact_dir=os.environ["AIGIS_TEST_MODEL_DIR"],
            transfer_dir=os.environ["AIGIS_TEST_TRANSFER_DIR"],
        )
        if model.transfer.info["bundle"] != "transfer-fused34-01":
            self.skipTest("requires the fused release")
        self.assertEqual(model.general_mode, "integrated")
        example = "CC(=O)Oc1ccccc1C(=O)O"
        result = model.predict(example, top_k=2637)
        rows = result["targets"]
        self.assertEqual(len({a["accession"] for a in rows}), 2637)
        self.assertEqual(result["candidate_count"], 2637)
        self.assertTrue(all(t["score"] > 0 for t in rows))
        self.assertTrue(
            all(t["strongest_link"] for t in rows if not t["has_ligand_records"])
        )
        self.assertEqual([t["rank"] for t in rows], list(range(1, 2638)))
        self.assertEqual(
            model.predict(example)["targets"][0]["accession"], rows[0]["accession"]
        )
        for bad in (0, True, 2638):
            with self.assertRaises(ValueError):
                model.predict(example, top_k=bad)
        with self.assertRaisesRegex(ValueError, "Input 1"):
            model.predict_many([" "])
        with self.assertRaises(TypeError):
            model.predict_many("CC")
        with self.assertRaises(ValueError):
            model.predict_many([])
