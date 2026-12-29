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

    def test_optional_worker_and_reviewed_library_are_pinned(self):
        self.assertEqual(batch.entrypoint(False), batch.WORKER)
        self.assertEqual(batch.entrypoint(True), batch.ACCELERATED)
        with patch.object(batch, "KERNEL_SHA", "0" * 64):
            self.assertEqual(batch.entrypoint(False), batch.WORKER)
            with self.assertRaisesRegex(ValueError, "acceleration source"):
                batch.entrypoint(True)

    def test_optional_receipts_identify_numerical_checks(self):
        proof = json.loads((ROOT / "docs/reviewed-acceleration.json").read_bytes())["source_launcher"]
        self.assertEqual(proof["launcher_sha256"], batch.script_sha(Path(batch.__file__)))
        active = None
        for group in proof["groups"]:
            record = dict(backend=group["backend"])
            if group["checks"]:
                active = group["checks"]
                record.update(acceleration=active)
            batch.backend(record)
        self.assertTrue(active)
        for changes in (dict(kernel_sha256="0" * 64), dict(checked={}), dict(calls={}),
                        dict(calls={}, checked={}), dict(checked=dict(active["checked"], field=False)),
                        dict(checked={"field": 1}, calls={"field": 1})):
            with self.subTest(change=changes), self.assertRaises(ValueError):
                batch.backend(dict(backend=batch.FAST_BACKEND, acceleration=dict(active, **changes)))
        for record in (dict(backend=batch.FAST_BACKEND), dict(backend="unsupported"),
                       dict(backend="shared-cpu", acceleration=active)):
            with self.assertRaises(ValueError):
                batch.backend(record)

    def test_large_requests_rejected_before_accelerated_worker_starts(self):
        sample = json.loads((EXAMPLE / "reviewed.json").read_bytes())
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            path = folder / "large.json"
            sample["queries"] = [dict(sample["queries"][0], query_id=f"row-{i}") for i in range(40)]
            path.write_text(json.dumps(sample), encoding="utf8")
            self.assertEqual(next(batch.load_cases([path]))[1].size, 40)
            with patch.dict(os.environ, {"TMPDIR": root, "PBS_JOBID": "offline-test"}), \
                    patch.object(batch.Installation, "read"), patch.object(batch, "process") as call:
                with self.assertRaisesRegex(ValueError, "39 rows"):
                    batch.execute([path], folder / "out", None, accelerated=True)
                call.assert_not_called()
                self.assertFalse((folder / "out").exists())

    def test_verification_detects_backend_from_completed_receipt(self):
        import contextlib
        import io
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            batch.main(["--verify", "--accelerated", "--output", "unused", "unused.json"])

    def test_requires_a_scheduled_allocation(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(RuntimeError):
                batch.environment(None, Path.cwd())


if __name__ == "__main__":
    unittest.main()
