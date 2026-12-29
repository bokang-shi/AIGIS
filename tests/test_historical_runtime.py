"""Ephemeral metadata-only fixtures for the optional historical operator."""
from pathlib import Path
import tempfile
import unittest

from aigis.release import historical as h
from research.phase20.interface import digest, encode


class HistoricalRuntime(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        for name in ("predictions.json", "complete.json"):
            (self.path / name).write_bytes(encode({"fixture": name}))
        self.result = {"mode": h.INDEPENDENT, "request_sha256": "a" * 64,
                       "provenance": {"packet": "b" * 64}}
        self.encoder = h._encoding({
            "key": {"resources": {"rdkit": "test-version"}},
            "versions": {"cuda": "test-cuda", "torch": "test-torch",
                         "numpy": "test-array", "device": "test-device"},
        })
        self.receiver = dict(system="test-os", machine="test-cpu", python="test-python",
                             numpy="test-array", torch="test-torch", threads=4)
        self.output = self.path / h.RUNTIME
        self.record = h._runtime(self.path, self.result, self.encoder, self.receiver)

    def store(self, **changes):
        data = encode(dict(self.record, **changes))
        self.output.write_bytes(data)
        return digest(data)

    def test_older_output_can_be_verified_without_metadata(self):
        self.assertEqual(h._read_runtime(self.path, self.result), {})
        with self.assertRaises(ValueError):
            h._read_runtime(self.path, self.result, "f" * 64)

    def test_digest_preserves_device_and_cpu_runtime(self):
        pin = self.store()
        receipt = h._read_runtime(self.path, self.result, pin)
        self.assertEqual(receipt["runtime_sha256"], pin)
        self.assertEqual(receipt["encoding"], self.encoder)
        self.assertEqual(receipt["ranking"], self.receiver)
        self.store(encoding=dict(self.encoder, device="another-device"))
        with self.assertRaises(ValueError):
            h._read_runtime(self.path, self.result, pin)

    def test_metadata_cannot_move_to_another_result_or_prefix(self):
        pin = self.store()
        for override in (dict(mode=h.JOINT), dict(request_sha256="d" * 64),
                         dict(provenance={"packet": "d" * 64})):
            with self.assertRaises(ValueError):
                h._read_runtime(self.path, dict(self.result, **override), pin)
        (self.path / "predictions.json").write_bytes(b"{}\n")
        with self.assertRaises(ValueError):
            h._read_runtime(self.path, self.result, pin)

    def test_reserved_fields_cannot_be_repurposed(self):
        for change in (dict(ranking=dict(self.receiver, threads=True)),
                       dict(ranking=dict(self.receiver, threads=25)),
                       dict(encoding=dict(self.encoder, device="line\nbreak")),
                       dict(encoding=dict(self.encoder, extra="unknown")),
                       dict(resident_sha256="f" * 64), dict(unlisted=True)):
            pin = self.store(**change)
            with self.assertRaises(ValueError):
                h._read_runtime(self.path, self.result, pin)
