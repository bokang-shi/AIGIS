"""Specialist routing and privacy tests. No access to any private inputs."""
from __future__ import annotations

import os
from pathlib import Path
import secrets
import sys
import tempfile
import unittest
from unittest.mock import patch

from aigis.release import cli, contracts, staging
from aigis.release.installation import Installation
from aigis.release.local_specialist import (
    DesktopSpecialist, SpecialistProblem, _env, _progress, stamp,
)
from aigis.release.provider import method


class LocalSpecialistTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.config = Installation.at_home(Path(tmp.name), established="agreement",
                                           reviewed=True, auxiliary_python=sys.executable)
        self.payload = dict(mode="Independent Prediction", coverage="established",
                            objective="balanced", response=False,
                            queries=[dict(query_id="example", smiles="OCC")])
        self.model = DesktopSpecialist.__new__(DesktopSpecialist)

    def test_opt_in(self):
        args = cli.parser().parse_args(["serve", "--installation", "normal.json"])
        self.assertIsNone(args.local_specialist)
        with self.assertRaises(ValueError):
            cli.execute(cli.parser().parse_args(
                ["serve", "--prepare-only", "--local-specialist", "unexpected.json"]))

    @patch("aigis.release.local_reviewed.supported")
    def test_local_worker_is_serial(self, supported):
        app = staging.Staging(secrets.token_urlsafe(36), self.config, provider=self.model,
                              local_reviewed=True)
        self.addCleanup(app.close)
        status = app.status()
        self.assertTrue(status["local_specialist"])
        self.assertEqual(status["available"], ["established", "reviewed"])
        self.assertEqual(status["provider_routes"], ["historical"])
        self.assertIsNone(app.jobs.remote)
        supported.assert_called_once()

    def test_reject_modified_model_before_encoding(self):
        from aigis.release.installation import file_sha
        with tempfile.TemporaryDirectory() as path:
            root = self.model.root = Path(path)
            self.model.path = root / "specialist.json"
            self.model.path.write_bytes(b"{}")
            self.model.config_hash = file_sha(self.model.path)
            weights = root / "weights"
            weights.write_bytes(b"original")
            self.model.files = {"weights": {"stat": stamp(weights)}}
            self.model.check()
            weights.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "assets changed"):
                self.model.check()
            self.model.path.write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "configuration changed"):
                self.model.check()

    def test_overlap_stops_before_any_worker_or_file_delivery(self):
        from research.phase20.interface import encode
        with tempfile.TemporaryDirectory() as path:
            self.model.root = Path(path)
            source, output = Path(path) / "input.json", Path(path) / "result"
            payload = dict(self.payload, queries=[dict(query_id="sample", smiles="CCO")])
            source.write_bytes(encode(payload))
            with (patch.object(self.model, "check"),
                  patch("aigis.release.local_specialist.overlap", return_value=[1]),
                  patch.object(self.model, "_call") as launch):
                with self.assertRaisesRegex(SpecialistProblem, "overlap at input 1"):
                    self.model.predict(source, output)
            launch.assert_not_called()
            self.assertFalse(output.exists())

    def test_no_silent_switch(self):
        self.model.accepts(contracts.parse(self.payload))
        for options in (dict(coverage="reviewed"), dict(objective="selective"), dict(response=True)):
            with self.assertRaises(ValueError):
                self.model.accepts(contracts.parse(dict(self.payload, **options)))

    def test_route_counts_distinct_molecules(self):
        from types import SimpleNamespace
        def choose(n):
            return method(SimpleNamespace(size=n + 2, smiles=tuple(range(n)) + (1, 2),
                                          mode="Joint Prediction", coverage="established",
                                          objective="balanced", response=False))
        self.assertEqual([choose(n) for n in (22, 23, 28, 29)], ["joint", "atom22", "atom22", "community"])
        with self.assertRaises(ValueError):
            choose(159)

    def test_no_session_secrets_or_raw_worker_messages(self):
        with patch.dict(os.environ, AIGIS_STAGING_TOKEN="secret"):
            self.assertNotIn("AIGIS_STAGING_TOKEN", _env(3))
        self.assertEqual(_progress("ENCODE 123.123 proposed 2 private", 6),
                         "Selecting candidates · 2 of 6")
        self.assertIsNone(_progress("ENCODE 123.123 proposed 87 private", 6))
        self.assertIsNone(_progress("ValueError: private", 6))

    def test_redacted_error_and_progress(self):
        req = contracts.parse(self.payload)
        for failure, expected in ((RuntimeError("private"), "Prediction could not"),
                                  (SpecialistProblem("Historical reference overlap"), "Historical reference")):
            pool = staging.Jobs(self.config, provider=self.model)
            with patch.object(pool.admission, "ready", True), patch.object(self.model, "check"), \
                    patch.object(self.model, "propose", side_effect=failure):
                job = pool.submit(self.payload, req, scheduled=True)
                pool.pool.shutdown(wait=True)
                result = pool.get(job, None)
                self.assertEqual(result["state"], "failed")
                self.assertTrue(result["detail"].startswith(expected))
                self.assertNotIn("private", result["detail"])
                self.assertEqual(result["downloads"], [])
            pool.close()


if __name__ == "__main__":
    unittest.main()
