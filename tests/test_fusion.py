"""Synthetic ranking and archive checks for Fusion. No model download is needed."""

import csv
import hashlib
import io
import os
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from aigis._prediction_cli import csv_text
from aigis.fusion import FusionPredictor, resources
from aigis.fusion._neighbours import Index, first
from aigis.predictor import TargetPredictor


class Offline(unittest.TestCase):
    def test_release(self):
        entry = resources.registry()["fusion-bg-01"]
        self.assertEqual(len(entry["files"]), 31)
        self.assertIn("W-bits.npy", entry["files"])
        self.assertIn("head-within.txt", entry["files"])

    def test_install_verify_damage(self):
        files = {"settings.json": b"{}", "member.bin": b"test"}
        entry = dict(
            files={k: hashlib.sha256(v).hexdigest() for k, v in files.items()},
            unpacked_bytes=sum(map(len, files.values())),
            view="sample",
        )
        with TemporaryDirectory() as tmp, patch.object(resources, "registry", return_value={"test": entry}):
            archive, root = Path(tmp) / "test.zip", Path(tmp) / "local"
            with ZipFile(archive, mode="x") as z:
                for name, data in files.items():
                    z.writestr(name, data)
            self.assertEqual(resources.install_model(archive, root)["bundle"], "test")
            with self.assertRaises(FileExistsError):
                resources.install_model(archive, root)
            with patch.dict(os.environ, {"AIGIS_FUSION_DIR": str(root)}):
                self.assertEqual(resources.verify_model()["files"], 2)
                (root / "member.bin").write_bytes(b"edit")
                with self.assertRaisesRegex(ValueError, "damaged"):
                    resources.verify_model()

    def test_dispatch(self):
        with patch("aigis.fusion.FusionPredictor") as new, patch("aigis.predictor.CompactPredictor") as old:
            predictor = TargetPredictor(fusion_dir="first", compact_dir="original")
            predictor.predict("query")
            old.return_value.predict.assert_called_once_with("query", top_k=10)
            predictor.predict_many(["a", "b"], task="fusion", top_k=5)
            new.return_value.predict_many.assert_called_once_with(["a", "b"], top_k=5)
            with self.assertRaises(ValueError):
                predictor.predict("query", task="fusion", exclude=["X"])
            self.assertEqual(TargetPredictor(fusion_dir="first").tasks, ("fusion",))

    def test_export(self):
        data = [
            {"rank": 1, "score": 0.2, "integration": "fusion", "broad_weight": 0.25, "stage": "reranked"},
            {"rank": 65, "score": None, "integration": "fusion", "broad_weight": None, "stage": "proposal"},
        ]
        result = {"id": "q", "targets": data, "integration": "fusion"}
        table = list(csv.DictReader(io.StringIO(csv_text([result], False))))
        self.assertEqual(table[0]["broad_weight"], "0.25")
        self.assertEqual(table[1]["score"], "")
        self.assertEqual(table[1]["stage"], "proposal")


class Retrieval(unittest.TestCase):
    def test_mean_and_morgan_dice(self):
        # Compare with a direct computation across several blocks and a partial last byte.
        rng = np.random.default_rng(46)
        n, block = 201, 32
        data = (rng.random((5, 224, 2048)) < 0.022).astype(np.uint8)
        data[:, 0] = data[:, 1]
        on = [np.flatnonzero(a) for a in data[:, 0]]
        on[2] = np.array([], dtype=int)
        layout = data.reshape(5, -1, block, 2048).transpose(0, 1, 3, 2)
        bits = np.packbits(layout, axis=3, bitorder="little")
        counts = data[:, :n].sum(axis=2).astype(np.uint16)
        index = Index(bits, counts)
        matrices = [
            2.0 * data[j, :n][:, x].sum(axis=1) / (len(x) + counts[j])
            for j, x in enumerate(on)
        ]
        scores = np.stack(matrices).astype(np.float32)
        for broad in (True, False):
            result = index.search(on, broad=broad)
            total = scores.sum(axis=0)
            ids = np.argsort(-total, kind="stable")[: 192 if broad else 128]
            values = total[ids] / 5
            if broad:
                top = np.argsort(-scores[0], kind="stable")[:32]
                ids = np.r_[ids, top]
                values = np.r_[values, scores[0, top]]
            np.testing.assert_array_equal(result["index"][0], ids)
            np.testing.assert_allclose(result["sim"][0], values, rtol=2e-7)
        np.testing.assert_array_equal(first(np.array([3, 3, 4, 3]), 3), [2, 0, 1])

    @unittest.skipUnless(find_spec("scipy"), "Requires the fusion extra")
    def test_support_and_response(self):
        from aigis.fusion._ranking import score

        cols = [
            "available", "support", "B_distance", "C_distance", "P23_distance",
            "W_distance", "wide_contrast", "profile",
        ]
        features = np.zeros((2, 3, len(cols)), dtype=np.float32)
        features[:, :, 0] = [0, 1, 1]
        features[:, :, 1] = [0, 1, 500]
        features[1, :, 4] = 0.7
        models = {k: np.zeros((2, 3), dtype="f") for k in (
            "time_rank", "time_response", "teacher_general", "weak", "lambda", "condition", "within"
        )}
        coefficients = dict.fromkeys(
            ["general", "specialist", "domain", "adjustment", "pair", "rescue", "evidence"], 1.0
        )
        old, weights = score(features, cols, models, coefficients)
        self.assertEqual(weights[0, 0], 0)
        self.assertGreater(weights[0, 2], weights[0, 1])
        self.assertLess(weights[1, 2], weights[0, 2])
        models["condition"][0, 1] = 3.0
        new, _ = score(features, cols, models, coefficients)
        self.assertGreater(new[0, 1], old[0, 1])
        np.testing.assert_array_equal(new[1], old[1])


@unittest.skipUnless(os.environ.get("AIGIS_TEST_FUSION_DIR"), "Requires an installed Fusion model")
class Installed(unittest.TestCase):
    def test_top_k_and_tail(self):
        predictor = FusionPredictor(os.environ["AIGIS_TEST_FUSION_DIR"])
        molecule = "CC(=O)Oc1ccccc1C(=O)O"
        full = predictor.predict(molecule, 2637)["targets"]
        self.assertEqual(len({hit["accession"] for hit in full}), 2637)
        self.assertAlmostEqual(sum(hit["score"] for hit in full[:64]), 1.0, places=5)
        self.assertTrue(all(hit["score"] is None for hit in full[64:]))
        self.assertEqual(full[:10], predictor.predict(molecule)["targets"])
        with self.assertRaises(ValueError):
            predictor.predict(molecule, 2638)
        with self.assertRaises(ValueError):
            predictor.predict("CC.CC")
