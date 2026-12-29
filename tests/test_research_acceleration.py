"""Exact CPU option and contract tests. No private training resources required."""
from pathlib import Path
import platform
import secrets
import sys
import unittest
from unittest.mock import patch

import numpy as np

from aigis.release import cli, installation, staging


class Acceleration(unittest.TestCase):
    def test_explicit_operator_choice(self):
        parser = cli.parser()
        for cmd in (["batch", "series", "one.json", "--installation", "cpu.json"],
                    ["serve", "--installation", "cpu.json", "--warm"], ["check"]):
            self.assertFalse(parser.parse_args(cmd).accelerated)
            self.assertTrue(parser.parse_args(cmd + ["--accelerated"]).accelerated)
        with self.assertRaisesRegex(ValueError, "warm"):
            staging.Staging(secrets.token_urlsafe(32), None, accelerated=True)
        with self.assertRaisesRegex(ValueError, "warm"):
            staging.serve(None, 8765, accelerated=True)

    def test_sources_and_platform(self):
        fast = installation.accelerated_backend()
        for name, sha in fast._SOURCES.items():
            self.assertEqual(installation.file_sha(installation.HERE / name), sha)
        with patch.object(installation, "ACCELERATION_SOURCE", "0" * 64):
            with self.assertRaisesRegex(ValueError, "implementation"):
                installation.accelerated_backend()
        with patch.object(fast.platform, "machine", return_value="arm64"):
            with self.assertRaisesRegex(RuntimeError, "x86-64"):
                fast.supported()
        with patch.object(fast.sys, "platform", "linux"), patch.object(fast.platform, "machine", return_value="x86_64"):
            with patch.object(Path, "read_text", return_value="flags : avx2 popcnt\nflags : popcnt"):
                with self.assertRaisesRegex(RuntimeError, "AVX2"):
                    fast.supported()
            with patch.object(Path, "read_text", return_value="flags : avx2 popcnt"), patch.object(fast.shutil, "which", return_value=None):
                with self.assertRaisesRegex(RuntimeError, "OpenMP"):
                    fast.supported()

    def test_unsigned_shift_and_signed_overflow_guard(self):
        fast = installation.accelerated_backend()
        x = np.array([[0, 65535, 32768, 65535]], dtype="u2")
        y = np.array([[32767, -32767, 0, 2], [-32767] * 4], dtype="i2")
        offset = fast._Reduction.offset(y)
        shifted = (x.astype("i8") - 32768) @ y.astype("i8").T + offset
        np.testing.assert_array_equal(shifted, x.astype("i8") @ y.astype("i8").T)
        for bad in (np.array([[-32768]], "i2"), y[:, ::2], y.astype("u2"), np.zeros((1, 10000), "i2")):
            with self.assertRaises(ValueError):
                fast._Reduction.offset(bad)

    def test_shared_state_expires_within_one_request(self):
        fast = installation.accelerated_backend()

        class Census:
            def compute(self, fp, threads):
                return fp.copy(), fp.copy(), None

        pair = fast._Readout(Census())
        a = np.zeros((1, 5, 256), "u1")
        b = np.ones_like(a)
        with self.assertRaises(RuntimeError):
            pair.consume(a, 2)
        pair.project(a, 2)
        with self.assertRaises(RuntimeError):
            pair.project(b, 2)
        with self.assertRaises(ValueError):
            pair.consume(b, 2)
        self.assertIsNone(pair.pending)
        pair.project(b, 2)
        with self.assertRaises(ValueError):
            pair.consume(b, 1)
        pair.project(a, 2)
        np.testing.assert_array_equal(pair.consume(a, 2), a)
        self.assertIsNone(pair.pending)

    @unittest.skipUnless(sys.platform == "linux" and platform.machine().lower() in ("x86_64", "amd64"),
                         "The optional CPU backend requires Linux x86-64.")
    def test_native_accuracy(self):
        fast = installation.accelerated_backend()
        try:
            fast.supported()
        except RuntimeError as exc:
            self.skipTest(str(exc))
        info = fast.preflight()
        self.assertIn(info["vector_bits"], (256, 512))
        self.assertEqual(info["retained_bank_bytes"], 2_399_780_100)
