"""The target index is an opt-in acceleration of the same molecular readout."""
import ctypes
from pathlib import Path
import secrets
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from aigis.release import cli, installation, staging


class TargetIndex(unittest.TestCase):
    def test_independent_of_repeated_row_switch(self):
        commands = (["batch", "out", "in.json", "--installation", "cpu.json"],
                    ["serve", "--installation", "cpu.json", "--warm"])
        for command in commands:
            for index in (False, True):
                for repeat in (False, True):
                    args = command + ["--accelerated"]
                    if index:
                        args.append("--target-index")
                    if repeat:
                        args.append("--reuse-repeats")
                    result = cli.parser().parse_args(args)
                    self.assertIs(result.target_index, index)
                    self.assertIs(result.reuse_repeats, repeat)
        with self.assertRaisesRegex(ValueError, "accelerated"):
            staging.Staging(secrets.token_urlsafe(32), None, target_index=True)
        with self.assertRaisesRegex(ValueError, "accelerated"):
            staging.serve(None, 8765, target_index=True)
        with self.assertRaisesRegex(ValueError, "warm"):
            staging.serve(None, 8765, accelerated=True, target_index=True)
        with self.assertRaisesRegex(ValueError, "accelerated"):
            staging.Staging(secrets.token_urlsafe(32), None, target_index="false")

    def test_independent_source_pins_and_established_reader(self):
        idx = installation.index_backend()
        self.assertEqual(installation.file_sha(installation.HERE / "target_index.py"), installation.INDEX_SOURCE)
        self.assertEqual(installation.file_sha(installation.HERE / "target_index.cpp"), installation.INDEX_KERNEL)
        for field in ("INDEX_SOURCE", "INDEX_KERNEL", "ACCELERATION_SOURCE"):
            with patch.object(installation, field, "0" * 64):
                with self.assertRaisesRegex(ValueError, "implementation"):
                    installation.index_backend()
        with self.assertRaisesRegex(ValueError, "verified"):
            idx.enable(SimpleNamespace(molecule=SimpleNamespace(offer=lambda: None)))

    def test_reject_inconsistent_support_before_calling_native_code(self):
        idx = installation.index_backend()
        support = np.zeros((12, 2117), dtype="i4")
        frame = (None, None, None, None, np.ones(7, dtype="u2"), None, support)
        for case in (-1, 6, 8):
            support[0, 0] = case
            with self.assertRaisesRegex(ValueError, "support"):
                idx._index(None, 7, frame)

    @unittest.skipUnless(sys.platform == "linux", "Optional compiled census uses Linux.")
    def test_ties_permutation_roles_and_local_solver(self):
        fast = installation.accelerated_backend()
        idx = installation.index_backend()
        folder = Path(__file__).resolve().parents[1] / "research/phase20/admission"
        if not (folder / "dual20.cpp").is_file():
            self.skipTest("Run in the source checkout to compile the upstream reference.")
        try:
            fast.supported()
        except RuntimeError as exc:
            self.skipTest(str(exc))
        lib = idx._library(folder)
        lib.aigis_scan.restype = ctypes.c_int
        lib.aigis_scan.argtypes = [ctypes.c_int] * 5 + [ctypes.c_void_p] * 11
        rng = np.random.default_rng(921)
        m, t = 39, 2117
        bank = rng.integers(0, 256, (m, 5, 256), dtype="u1")
        bank[9:12] = bank[0]
        counts = np.unpackbits(bank, axis=2).sum(2).astype("i2")
        ptr = np.arange(0, 2 * m + 1, 2, dtype="i4")
        target = np.tile(np.array([0, t - 1], dtype="i2"), m)
        target[3::6] = 125
        code = rng.integers(0, 2048, 2 * m, dtype="u2") | 1
        decoy = rng.permutation(m).astype("i4")
        support = np.zeros((12, t), dtype="i4")
        for bit in range(11):
            support[bit] = np.bincount(target[code & (1 << bit) != 0], minlength=t)
        support[11] = support[0]
        ref = object.__new__(fast._Census)
        ref.arrays = (bank, counts, ptr, target, code, decoy, support)
        indexed = object.__new__(idx._Indexed)
        ref.count = indexed.count = m
        ref.lib = indexed.lib = lib
        indexed.arrays = idx._index(lib, m, ref.arrays)
        self.assertFalse(any(a.flags.writeable for a in indexed.arrays[-3:]))
        fp = bank[:6].copy()
        fp[0], fp[1] = 0, 255
        expected = ref.compute(fp, 1, sample=True)
        np.testing.assert_array_equal(expected[2][0, 0], np.arange(m - 1, m - 13, -1))
        for threads in (1, 2):
            actual = indexed.compute(fp, threads, sample=True)
            for got, wanted in zip(actual, expected, strict=True):
                np.testing.assert_array_equal(got.view("u4"), wanted.view("u4"))
        support[1, 0] += 1
        with self.assertRaisesRegex(ArithmeticError, "index"):
            idx._index(lib, m, ref.arrays)


if __name__ == "__main__":
    unittest.main()
