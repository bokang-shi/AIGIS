"""Dual-catalogue routing checks. No private weights or scheduled requests."""
from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
import secrets
import sys
import tempfile
import unittest
from unittest.mock import patch

from aigis.release import _desktop_worker as desktop, cli, local_reviewed, staging
from aigis.release.installation import Installation, file_sha
from aigis.release.session import Session
from research.phase20.interface import encode


class DesktopTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name).resolve()
        self.token = secrets.token_urlsafe(32)
        self.config = Installation.at_home(self.root, established="agreement", reviewed=True,
                                          auxiliary_python=sys.executable, response=True)

    def test_no_implicit_switch_to_desktop_or_cluster(self):
        parser = cli.parser()
        local = ["serve", "--installation", "model.json"]
        self.assertFalse(parser.parse_args(local).local_reviewed)
        self.assertTrue(parser.parse_args(local + ["--local-reviewed"]).local_reviewed)
        with self.assertRaises(ValueError):
            staging.Staging(self.token, None, local_reviewed=True)
        with patch.dict(os.environ, {"PBS_JOBID": ""}):
            with staging.local_server(0, self.token, self.config) as http:
                self.assertEqual(http.get_app().status()["available"], ["established"])

    def test_windows_library_required(self):
        Path(self.config.roots["XVIII"]).mkdir()
        with patch.object(sys, "platform", "win32"), patch.dict(os.environ, {"PBS_JOBID": ""}):
            with self.assertRaisesRegex(ValueError, "series.dll"):
                local_reviewed.supported(self.config)
            dll = self.config.path("XVIII/" + local_reviewed.SERIES)
            dll.parent.mkdir(parents=True)
            dll.write_bytes(b"unapproved build")
            with self.assertRaisesRegex(ValueError, "series.dll"):
                local_reviewed.supported(self.config)
        self.assertEqual(file_sha(local_reviewed.batch_module()), local_reviewed.BATCH_SHA)

    def test_both_catalogues_local_and_unavailable_joint_selective(self):
        with patch.object(local_reviewed, "supported"):
            with staging.local_server(0, self.token, self.config, local_reviewed=True, warm=True) as http:
                app = http.get_app()
                status = app.status()
                self.assertEqual(status["available"], ["established", "reviewed"])
                self.assertEqual(status["provider_routes"], [])
                self.assertTrue(status["response"])
                profiles = [(p["mode"], p["objective"]) for p in status["profiles"]
                            if p["coverage"] == "reviewed"]
                self.assertIn(("Independent Prediction", "selective"), profiles)
                self.assertIn(("Joint Prediction", "balanced"), profiles)
                self.assertNotIn(("Joint Prediction", "selective"), profiles)
                self.assertIsNone(app.jobs.reviewed._proc)
                self.assertFalse(app.jobs.session.installation.reviewed)
                self.assertFalse(app.jobs.session.installation.response)
                self.assertEqual(app.jobs.session.installation.established, "agreement")

    def test_platform_check_is_specific_to_the_native_library(self):
        win = dict(kernel=desktop.KERNEL_WINDOWS, axis="human", procedure="development")
        alternate = dict(win, kernel=desktop.KERNEL_LINUX)
        fingerprint = lambda data: sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
        native = fingerprint(win)
        scorer = "AIGIS-18-Broad-" + native[:18]
        with patch.object(desktop, "BROAD_WINDOWS", native), patch.object(
                desktop, "BROAD_LINUX", fingerprint(alternate)):
            desktop._validate_broad(win, scorer)
            for name, value in (("kernel", desktop.KERNEL_LINUX), ("axis", "changed")):
                with self.assertRaises(ValueError):
                    desktop._validate_broad(dict(win, **{name: value}), scorer)
            with self.assertRaises(ValueError):
                desktop._validate_broad(win, "unexpected")
        self.assertEqual(desktop.KERNEL_WINDOWS, local_reviewed.SERIES_SHA)

    def test_idle_release_keeps_active_predictions(self):
        with patch.object(local_reviewed, "supported"):
            session = local_reviewed.ReviewedSession(self.config)
        with patch.object(session, "_release") as release, patch.object(
                local_reviewed.time, "monotonic", return_value=local_reviewed.IDLE_SECONDS + 1):
            session._proc = object()
            session._last_used = 100
            session.expire()
            session._last_used = 0
            with session._lock:
                session.expire()
            release.assert_not_called()
            session.expire()
            release.assert_called_once()
        with Session(staging._cpu(self.config, local_reviewed=True)) as cpu:
            cpu.unload()
            self.assertFalse(cpu._closed)

    def test_private_display_metadata_is_optional_and_bound(self):
        path = self.config.path("XVIII/registry/full/reviewed.tsv")
        path.parent.mkdir(parents=True)
        raw = encode(dict(coverage="reviewed", results=[dict(targets=[dict(accession="AA")])]))
        self.assertEqual(staging._symbols(self.config, raw), {})
        path.write_bytes(b"acc\tgene\nAA\tGeneA\nBB\tGeneB\n")
        with patch.object(staging, "REVIEWED_SYMBOLS", file_sha(path)):
            self.assertEqual(staging._symbols(self.config, raw), {"AA": "GeneA"})
            path.write_bytes(b"acc\tgene\nAA\tOther\n")
            self.assertEqual(staging._symbols(self.config, raw), {})


if __name__ == "__main__":
    unittest.main()
