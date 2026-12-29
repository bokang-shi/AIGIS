"""Input and offline receipt checks for the separate reviewed-human batch helper."""
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "research"
SPEC = importlib.util.spec_from_file_location("reviewed_batch", ROOT / "scripts" / "reviewed_batch.py")
batch = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(batch)


class ReviewedBatchTests(unittest.TestCase):
    def test_worker_is_pinned_and_inputs_are_distinct(self):
        self.assertEqual(batch.script_sha(batch.WORKER), batch.WORKER_SHA)
        paths = [EXAMPLE / "reviewed.json", EXAMPLE / "reviewed.json"]
        rows = list(batch.load_cases(paths))
        self.assertEqual(len(rows), 2)
        self.assertIsNot(rows[0][1], rows[1][1])
        self.assertEqual(rows[0][1].raw_sha256, rows[1][1].raw_sha256)

    def test_reject_established_coverage_and_invalid_count(self):
        for files in ([], [EXAMPLE / "single.json"], [EXAMPLE / "reviewed.json"] * 513):
            with self.subTest(size=len(files)), self.assertRaises(ValueError):
                list(batch.load_cases(files))

    def test_guard_against_ineligible_routes(self):
        source = json.loads((EXAMPLE / "library.json").read_bytes())
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "library.json"
            for extra in (dict(objective="selective"), dict(orders=[]), dict(role=0)):
                path.write_text(json.dumps(dict(source, coverage="reviewed", **extra)), encoding="utf8")
                with self.subTest(change=extra), self.assertRaises(ValueError):
                    list(batch.load_cases([path]))

    def test_refuse_incomplete_or_changed_manifest(self):
        with tempfile.TemporaryDirectory() as root:
            out = Path(root)
            case = [EXAMPLE / "reviewed.json"]
            with self.assertRaises(ValueError):
                batch.inspection(case, out)
            (out / "batch.json").write_bytes(batch.encode(dict(schema="different")))
            with self.assertRaises(ValueError):
                batch.inspection(case, out)

    def test_requires_a_scheduled_allocation(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(RuntimeError):
                batch.environment(None, Path.cwd())


if __name__ == "__main__":
    unittest.main()
