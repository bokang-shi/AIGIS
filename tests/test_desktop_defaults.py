"""Installation selection and compatibility at the public entry points."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from aigis import __version__
from aigis.release import cli, contracts, prediction


class DesktopDefaults(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.path = self.root / "AIGIS" / __version__ / "aigis.json"
        self.path.parent.mkdir(parents=True)
        self.parts = ("installation", "admission", "runtime")
        self.files = tuple(self.path.parent / item for item in self.parts)
        for file in self.files:
            file.write_text("{}", encoding="utf-8")
        self.path.write_text(json.dumps({k: k for k in self.parts}), encoding="utf-8")
        env = patch.dict(os.environ, {"LOCALAPPDATA": str(self.root), "AIGIS_INSTALLATION": "",
                                      "PBS_JOBID": ""})
        env.start()
        self.addCleanup(env.stop)

    def test_versioned_path_is_local_to_windows(self):
        self.assertEqual(prediction.default_installation(), self.path if os.name == "nt" else None)
        os.environ["PBS_JOBID"] = "123.example"
        self.assertIsNone(prediction.default_installation())

    def test_explicit_path_wins_and_relative_environment_fails(self):
        os.environ["AIGIS_INSTALLATION"] = str(self.path)
        self.assertEqual(prediction.configuration(), self.files)
        other = self.root / "cpu.json"
        other.write_text("{}", encoding="utf-8")
        self.assertEqual(prediction.configuration(other), (other, None, None))
        os.environ["AIGIS_INSTALLATION"] = "aigis.json"
        with self.assertRaisesRegex(ValueError, "absolute path"):
            prediction.configuration()

    def test_no_search_in_request_directory(self):
        with patch.dict(os.environ, {"LOCALAPPDATA": ""}):
            original = Path.cwd()
            try:
                os.chdir(self.path.parent)
                self.assertIsNone(prediction.default_installation())
            finally:
                os.chdir(original)

    def test_preview_ignores_default(self):
        os.environ["AIGIS_INSTALLATION"] = str(self.path)
        with patch("aigis.release.staging.serve") as serve:
            self.assertEqual(cli.main(["serve"]), 0)
            self.assertEqual(serve.call_args.args[0], self.path)
            self.assertEqual(cli.main(["serve", "--prepare-only"]), 0)
            self.assertIsNone(serve.call_args.args[0])

    def test_batch_resolves_cache_and_predict_accepts_default(self):
        os.environ["AIGIS_INSTALLATION"] = str(self.path)
        self.assertIsNone(cli.parser().parse_args(["predict", "in.json", "out"]).installation)
        with patch("aigis.release.fast_runtime.batch", return_value=None) as batch:
            self.assertEqual(cli.main(["batch", "out", "in.json"]), 0)
            self.assertEqual(batch.call_args.args[-3:], self.files)

    def test_previous_release_receipt_only_when_valid(self):
        source = Path(__file__).resolve().parents[1] / "examples/research/single.json"
        query = contracts.read_request(source)[1]
        folder = self.root / "prepared"
        receipt = contracts.prepare(query, folder)
        self.assertEqual(receipt["release"], __version__)
        complete = folder / "complete.json"
        receipt["release"] = "1.1.0"
        complete.write_text(json.dumps(receipt), encoding="utf-8")
        contracts.verify(folder, query)
        receipt["release"] = "99.0.0"
        complete.write_text(json.dumps(receipt), encoding="utf-8")
        with self.assertRaises(ValueError):
            contracts.verify(folder, query)
