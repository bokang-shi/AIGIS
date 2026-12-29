"""Tests for the optional exact H preflight. No protected donor records are used."""
from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from rdkit import DataStructs, rdBase

from aigis._molecule import fingerprints

PATH = Path(__file__).resolve().parents[1] / "scripts" / "historical_alias_guard.py"
SPEC = importlib.util.spec_from_file_location("historical_alias_guard", PATH)
guard = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(guard)


def fixture(words):
    return dict(mode="Joint Prediction", coverage="established", objective="balanced",
                response=False, queries=[{"query_id": str(i), "smiles": s}
                                           for i, s in enumerate(words)])


class HistoricalAliasGuard(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.request = Path(folder.name) / "library.json"
        self.history = Path(folder.name) / "history.npz"
        self.history.write_bytes(b"unverified")
        self.request.write_text(json.dumps(fixture(["CCO", "CCN", "OCC"])), encoding="ascii")

    def call(self, molecule):
        raw = DataStructs.BitVectToBinaryText(fingerprints(molecule)[0])
        known = np.frombuffer(raw, dtype="V256")
        output = io.StringIO()
        with patch.object(guard, "load_history", return_value=known), \
                patch.object(rdBase, "rdkitVersion", "2024.03.4"), redirect_stdout(output):
            code = guard.main([str(self.request), "--history", str(self.history)])
        self.assertNotIn("CCO", output.getvalue())
        return code, json.loads(output.getvalue())

    def test_stop_includes_both_alias_positions(self):
        code, report = self.call("CCO")
        self.assertEqual((code, report["status"], report["overlap_rows_one_based"]),
                         (3, "refused", [1, 3]))

    def test_distinct_query_may_pass_this_guard(self):
        code, report = self.call("CCCO")
        self.assertEqual((code, report["status"], report["rows"]), (0, "clear", 3))

    def test_preflight_preserves_full_library_positions(self):
        self.request.write_text(json.dumps(fixture(["CCN"] * 160 + ["CCO"])), encoding="ascii")
        self.assertEqual(self.call("CCO")[1]["overlap_rows_one_based"], [161])

    def test_history_verification_precedes_loading(self):
        with patch.object(np, "load") as opened:
            with self.assertRaisesRegex(ValueError, "digest"):
                guard.load_history(self.history)
            opened.assert_not_called()

    def test_refuse_unsupported_chemistry_version(self):
        with patch.object(rdBase, "rdkitVersion", "different"), self.assertRaisesRegex(ValueError, "RDKit"):
            guard.check(self.request, self.history)
