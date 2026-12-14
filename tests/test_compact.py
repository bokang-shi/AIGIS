"""Offline tests. The optional integration tests use separately authorised local weights."""

import csv
import hashlib
import importlib.util
import io
import json
import os
import tempfile
import unittest
import warnings
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from aigis.cli import main
from aigis.compact import CompactPredictor, install_model, verify_model
from aigis.compact.resources import model_path, registry

CAFFEINE = "Cn1c(=O)c2c(ncn2C)n(C)c1=O"
ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"


def call(*args):
    output = io.StringIO()
    error = io.StringIO()
    with redirect_stdout(output), redirect_stderr(error):
        status = main(["compact", *map(str, args)])
    return status, output.getvalue(), error.getvalue()


class TemporaryFiles(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.archive = self.root / "model.zip"
        self.destination = self.root / "model"


class Resources(TemporaryFiles):
    def setUp(self):
        super().setUp()
        self.files = {"settings.json": b'{"model":"fixture"}', "array.npz": b"fixture"}
        record = {
            "files": {k: hashlib.sha256(v).hexdigest() for k, v in self.files.items()},
            "view": "toy",
            "unpacked_bytes": sum(map(len, self.files.values())),
        }
        self.enterContext(
            patch("aigis.compact.resources.registry", return_value={"sample": record})
        )

    def package(self, extra=None):
        with ZipFile(self.archive, "w") as archive:
            for item in self.files.items():
                archive.writestr(*item)
            if extra:
                archive.writestr(*extra)

    def test_verified_install_and_prevent_overwrite(self):
        self.package()
        status, data, err = call(
            "install", self.archive, "--model-dir", self.destination
        )
        self.assertEqual(status, 0, err)
        self.assertEqual(
            json.loads(data), {"bundle": "sample", "reference_view": "toy", "files": 2}
        )
        with self.assertRaises(FileExistsError):
            install_model(self.archive, self.destination)
        with patch.dict(os.environ, {"AIGIS_COMPACT_DIR": str(self.destination)}):
            self.assertEqual(verify_model()["bundle"], "sample")
            self.assertEqual(call("verify")[0], 0)
            self.assertEqual(model_path(self.root), self.root)

    def test_damaged_after_installation(self):
        self.package()
        install_model(self.archive, self.destination)
        path = self.destination / "array.npz"
        path.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "array.npz"):
            CompactPredictor(self.destination)
        path.unlink()
        self.assertEqual(call("verify", "--model-dir", self.destination)[0], 2)
        (self.destination / "settings.json").write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "settings"):
            verify_model(self.destination)

    def test_bad_hash_is_atomic_and_can_retry(self):
        self.files["array.npz"] = b"damaged"
        self.package()
        with self.assertRaisesRegex(ValueError, "checksum"):
            install_model(self.archive, self.destination)
        self.assertEqual(list(self.root.iterdir()), [self.archive])
        self.files["array.npz"] = b"fixture"
        self.package()
        self.assertEqual(
            install_model(self.archive, self.destination)["bundle"], "sample"
        )

    def test_unknown_duplicate_escaping_or_corrupt_files_are_rejected(self):
        for extra in ["extra.py", "settings.json", "../escape"]:
            with self.subTest(extra=extra), warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                self.package((extra, b""))
                with self.assertRaises(ValueError):
                    install_model(self.archive, self.destination)
                self.assertFalse(self.destination.exists())
                self.assertFalse((self.root / "escape").exists())
        self.archive.write_bytes(b"not a ZIP")
        with self.assertRaisesRegex(ValueError, "archive"):
            install_model(self.archive, self.destination)


class CommandLine(TemporaryFiles):
    def test_real_registry_and_no_implicit_download(self):
        status, data, err = call("list")
        self.assertEqual(status, 0, err)
        models = json.loads(data)
        self.assertEqual({r["bundle"] for r in models}, set(registry()))
        self.assertEqual(
            {r["reference_view"] for r in models},
            {"scaffold_disjoint", "compound_disjoint"},
        )
        with patch.dict(os.environ, {}, clear=True):
            status, _, err = call("predict", "--smiles", "CC")
            self.assertEqual(status, 2)
            self.assertIn("AIGIS_COMPACT_DIR", err)

    def test_invalid_input_never_overwrites(self):
        data = self.root / "input.csv"
        data.write_text("id,formula\nX,CC\n")
        self.assertIn("smiles", call("predict", "--input", data)[2])
        self.assertEqual(call("predict", "--smiles", "CC", "--top-k", "0")[0], 2)
        self.assertIn(
            "already exists", call("predict", "--smiles", "CC", "--output", data)[2]
        )
        self.assertEqual(data.read_text(), "id,formula\nX,CC\n")

    def test_csv_batch_order_and_safe_ids(self):
        data = self.root / "input.csv"
        data.write_text('id,smiles\n"chemical, a",CC\n=1+1,CCC\n', encoding="utf-8-sig")
        with patch("aigis.compact.cli.CompactPredictor") as api:
            api.return_value.predict_many.return_value = [
                {"bundle": "fixture", "targets": [{"rank": 1, "symbol": symbol}]}
                for symbol in ["A", "B"]
            ]
            status, output, err = call(
                "predict", "--input", data, "--format", "csv", "--top-k", 1
            )
            self.assertEqual(status, 0, err)
            api.return_value.predict_many.assert_called_once_with(
                ["CC", "CCC"], top_k=1
            )
            rows = list(csv.DictReader(io.StringIO(output)))
            self.assertEqual([r["id"] for r in rows], ["chemical, a", "'=1+1"])
            self.assertEqual([r["symbol"] for r in rows], ["A", "B"])

    def test_smiles_lines_json_and_missing_directory(self):
        data = self.root / "input.smi"
        data.write_text(" C \n\n O \n", encoding="utf-8")
        with patch("aigis.compact.cli.CompactPredictor") as api:
            api.return_value.predict_many.return_value = [
                {"targets": []},
                {"targets": []},
            ]
            status, output, err = call(
                "predict", "--input", data, "--model-dir", self.destination
            )
            self.assertEqual(status, 0, err)
            self.assertEqual([r["id"] for r in json.loads(output)], ["1", "3"])
            api.return_value.predict_many.assert_called_once_with(["C", "O"], top_k=10)
        self.assertEqual(call("verify", "--model-dir", self.destination)[0], 2)

    def test_api_validation(self):
        client = object.__new__(CompactPredictor)
        with patch.object(client, "_model", create=True) as model:
            model.db.global_index = np.arange(3)
            for k in (0, 4, 1.5, True):
                with self.assertRaises(ValueError):
                    client.predict("C", top_k=k)
            for entry in ("", "CC name", None):
                with self.assertRaisesRegex(ValueError, "Input 1"):
                    client.predict_many([entry], top_k=1)
        with self.assertRaises(TypeError):
            client.predict_many("CC")
        with self.assertRaises(ValueError):
            client.predict_many([])


@unittest.skipUnless(
    importlib.util.find_spec("lightgbm"),
    "install the compact extra for numerical tests",
)
class Numerics(unittest.TestCase):
    def test_positive_ties_and_group_normalisation(self):
        from aigis.compact._engine import normalize, strongest

        np.testing.assert_array_equal(
            strongest(np.array([0.2, 0.4, 0.4, 0.1, -1.0]), 2), [1, 2]
        )
        np.testing.assert_array_equal(strongest(np.array([-1.0, 0.0]), 8), [])
        np.testing.assert_allclose(normalize([[1, 3], [9, 9]]), [-0.5, 0.5])

    def test_sparse_single_molecule_agrees_with_dense_matrix(self):
        from aigis.compact._engine import run8

        data = {"features": ["bits"]}
        rng = np.random.default_rng(7)
        for layer, shape in (
            ("first", (6, 8)),
            ("second", (6, 6)),
            ("act", (2, 6)),
            ("obs", (2, 6)),
            ("cond", (2, 6)),
        ):
            data[layer] = rng.integers(-8, 8, size=shape, dtype=np.int8)
            data[layer + "_mult"] = np.float32(0.07)
            data[layer + "mean"] = np.float32(0.1)
            data[layer + "bias"] = np.float32(0.3)
            data[layer + "scale"] = np.float32(0.8)
        fp = rng.integers(0, 2, size=(4, 8))
        many = run8(data, {"bits": fp})
        few = np.concatenate([run8(data, {"bits": row[None]}) for row in fp], 1)
        self.assertEqual(many.shape, (3, 4, 2))
        np.testing.assert_allclose(many, few, rtol=1e-5, atol=1e-6)


@unittest.skipUnless(
    os.environ.get("AIGIS_TEST_MODEL_DIR"), "requires separate local compact resources"
)
class InstalledModel(TemporaryFiles):
    def test_live_cpu_and_batch(self):
        directory = os.environ["AIGIS_TEST_MODEL_DIR"]
        client = CompactPredictor(directory)
        first = client.predict(CAFFEINE, top_k=3)
        self.assertEqual(first["protein_index_size"], 2637)
        upper = {"scaffold_disjoint": 1432, "compound_disjoint": 1493}
        self.assertEqual(
            first["candidate_universe_size"], upper[first["reference_view"]]
        )
        self.assertLessEqual(first["candidate_count"], first["candidate_universe_size"])
        self.assertEqual(len({t["accession"] for t in first["targets"]}), 3)
        self.assertEqual([t["rank"] for t in first["targets"]], [1, 2, 3])
        self.assertEqual(first, client.predict_many([CAFFEINE, ASPIRIN], top_k=3)[0])
        output = self.root / "batch.json"
        status, _, err = call(
            "predict",
            "--model-dir",
            directory,
            "--smiles",
            CAFFEINE,
            ASPIRIN,
            "--top-k",
            3,
            "--output",
            output,
        )
        self.assertEqual(status, 0, err)
        results = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0], dict(id="1", **first))
        with self.assertRaisesRegex(ValueError, "Input 2"):
            client.predict_many(["CC", "C1"])
        with self.assertRaises(ValueError):
            client.predict("CC", 2638)
