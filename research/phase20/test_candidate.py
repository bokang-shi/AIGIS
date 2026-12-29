"""Check private worker policy selection and the two-stage library calculation."""
import json
import runpy
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from . import candidate
from .direct import KernelRequest, deliver_rows, predict
from .interface import Request, INDEPENDENT, JOINT, encode
from .joint.check import verify


class Candidate(unittest.TestCase):
    @staticmethod
    def request(mode, objective="balanced"):
        return Request(mode, "established", objective, False, ("q", "r"), ("CC", "CN"), "a" * 64)

    def test_files_match_model_index(self):
        path = candidate.ROOT / "native"
        index = json.loads((path / "evidence" / "error_service.json").read_bytes())
        self.assertEqual(index["signature"], candidate.CALIBRATOR)
        self.assertEqual(sum(map(len, index["weights"].values())), 26)
        for name, key in index["source_lf"].items():
            verify(path / name, key, lf=True)
        for name, key in candidate.MOLECULAR.items():
            self.assertEqual(index["source_lf"][name], key)
        location, items = candidate.relay_sources()
        self.assertEqual(len(items), 4)
        for name, key in items.items():
            verify(location / name, key)

    def test_averaged_policy_uses_separate_labels(self):
        path = candidate.ROOT / "joint" / "combined_calibrations20.py"
        verify(path, candidate.COMBINATION)
        names = {i: f"P{i:05d}" for i in range(10)}
        for mode, voters, operation in ((INDEPENDENT, None, "average_residual"),
                                        (JOINT, 1, "average_residual"), (JOINT, 2, "average_relay")):
            for objective in ("balanced", "selective"):
                request = KernelRequest(mode, "established", objective, False, ("q", "r"), ("CC", "CN"), "a" * 64)
                data = deliver_rows(request, [0, 1], [list(names)] * 2,
                                    names, dict(voters=voters, procedure="candidate-average"))
                expected = operation + ("_selective" if objective == "selective" else "")
                self.assertEqual([x["applied"] for x in data["results"]], [expected] * 2)

    @unittest.skipUnless(find_spec("numpy") and find_spec("threadpoolctl"), "Requires numerical packages")
    def test_explicit_calibration_only(self):
        for flags in (dict(candidate_config="x", average_config="y"),
                      dict(average_config="x", kernel=True), dict(kernel=1)):
            with self.assertRaisesRegex(ValueError, "Choose one molecular calibration"):
                predict(self.request(INDEPENDENT), Path("unused"), **flags)

    def test_binding_is_local_and_complete(self):
        with TemporaryDirectory() as scratch:
            path = Path(scratch) / "config.json"
            body = {k: scratch for k in candidate.PATHS}
            path.write_bytes(encode(body))
            self.assertEqual(candidate.bindings(path), (path.parent.resolve(),) * 3)
            for invalid in ({}, dict(body, models="."), dict(body, private="override")):
                path.write_bytes(encode(invalid))
                with self.assertRaises(ValueError):
                    candidate.bindings(path)

    def test_distinct_molecular_and_library_labels(self):
        axis = {i: f"P{i:05d}" for i in range(10)}
        for mode, voters, expected in [(INDEPENDENT, None, "molecular_residual"),
                                       (JOINT, 1, "molecular_residual"),
                                       (JOINT, 2, "residual_relay")]:
            body = deliver_rows(self.request(mode), [0, 1], [list(axis)] * 2, axis,
                                dict(voters=voters, procedure="candidate-v2"))
            self.assertEqual([r["applied"] for r in body["results"]], [expected] * 2)

    @unittest.skipUnless(find_spec("numpy") and find_spec("scipy"), "Requires NumPy and SciPy")
    def test_relay_by_enumeration(self):
        job = runpy.run_path(str(candidate.ROOT / "joint" / "two_step20.py"))
        self.assertEqual(job["exercise"](), 8)

    @unittest.skipUnless(find_spec("numpy") and find_spec("threadpoolctl"), "Requires numerical packages")
    def test_resource_bounds(self):
        with self.assertRaises(ValueError):
            predict(self.request(INDEPENDENT), None, threads=21, candidate_config="unused")

    @unittest.skipUnless(find_spec("numpy"), "Requires NumPy")
    def test_training_screen(self):
        import numpy as np
        from .native.chemistry_clear20 import index, Guard
        from .interface import digest
        raw = np.array([letter * 14 for letter in "ABCDE"])
        neutral = np.array([letter * 14 for letter in "FABGH"])
        fp = np.zeros((5, 5, 256), dtype=np.uint8)
        fp[1:, 0, 0] = [1, 2, 0, 4]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "bank.npz"
            np.savez(path, **index(raw[:1], neutral[:1], fp[:1]))
            gate = Guard(path, digest(path.read_bytes()))
            ok = gate.check(raw, neutral, fp, np.ones(5, dtype=bool))
            self.assertEqual(ok.tolist(), [False, False, True, False, True])
            self.assertFalse(gate.check(raw, neutral, fp, ~ok).any())
            with self.assertRaises(ValueError):
                Guard(path, "0" * 64)
            with self.assertRaises(ValueError):
                gate.check(raw, neutral, fp, np.ones(5))
        verify(candidate.ROOT / "native" / "chemistry_clear20.py", candidate.CHECK)

    def test_tanimoto_resources(self):
        cfg = candidate.kernel_index()
        self.assertEqual(sum(map(len, cfg["weights"].values())), 31)
        self.assertEqual(len(cfg["source_lf"]), 9)
        paths = candidate.kernel_paths(candidate.ROOT)
        self.assertEqual([p.name for p in paths], ["deployment", "support", "deployment"])
        self.assertEqual(cfg["signature"], candidate.KERNEL_MODEL)
        with self.assertRaises(ValueError):
            predict(self.request(INDEPENDENT), None, candidate_config="wrong", kernel=True)
        with self.assertRaises(ValueError):
            predict(self.request(JOINT), None, kernel=True, threads=21)

    def test_tanimoto_response_labels(self):
        for mode, voters, expected in [(INDEPENDENT, None, "kernel_residual"),
                                       (JOINT, 1, "kernel_residual"),
                                       (JOINT, 2, "kernel_relay")]:
            axis = {i: f"P{i:05d}" for i in range(10)}
            body = deliver_rows(self.request(mode), [0, 1], [list(axis)] * 2, axis,
                                dict(voters=voters, procedure="candidate-kernel"))
            self.assertEqual([r["applied"] for r in body["results"]], [expected] * 2)
