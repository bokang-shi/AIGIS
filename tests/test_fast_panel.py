"""No private assets. Exercise mapped coefficients and guarded cross-worker reuse."""
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from aigis.release import fast_panel as panel
from aigis.release.fast_panel_response import FastResponse
from research.phase20.interface import Request


class PanelTest(unittest.TestCase):
    def test_changed_support_file_fails_before_mapping(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "omit01.npz"
            path.write_bytes(b"first")
            initial = {path: panel._stamp(path.stat())}
            path.write_bytes(b"changed support")
            model = SimpleNamespace(files=[(path, "0" * 64)], engine=None, threads=1)
            with self.assertRaisesRegex(ValueError, "changed while loading"):
                panel._Mapped(model, None, initial)
            with self.assertRaisesRegex(ValueError, "Changed molecular"):
                panel._Mapped(model, None)

    def test_support_mapping_is_read_only_and_rejects_incompatible_storage(self):
        expected = np.arange(2117 * 10, dtype="<i2").reshape(2117, 5, 2, 1)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "support.npz"
            np.savez(path, fp=np.zeros((1, 5, 256), "u1"), coefficients=expected)
            with path.open("rb") as f:
                actual = panel._map_coefficients(f, 1)
                with self.assertRaisesRegex(ValueError, "dimensions"):
                    panel._map_coefficients(f, 2)
            self.assertIsInstance(actual, np.memmap)
            self.assertFalse(actual.flags.writeable)
            np.testing.assert_array_equal(actual, expected)
            del actual
            np.savez_compressed(path, coefficients=expected)
            with path.open("rb") as f, self.assertRaisesRegex(ValueError, "stored"):
                panel._map_coefficients(f, 1)

    def test_exact_chemistry_cache_scope(self):
        r = Request("Independent Prediction", "established", "balanced", False,
                    ("a", "b"), ("CC", "O"), "0" * 64)
        fp = np.arange(2 * 5 * 256, dtype="u1").reshape(2, 5, 256)
        raw = np.array([b"C" * 14, b"O" * 14])
        clear = np.array([True, False])
        key = panel._identity(r, fp, raw, raw, clear)
        presentation = replace(r, ids=("one", "two"), response=True,
                               objective="selective", mode="Joint Prediction")
        self.assertEqual(key, panel._identity(presentation, fp, raw, raw, clear))
        self.assertNotEqual(key, panel._identity(r, fp, raw, raw, ~clear))
        self.assertNotEqual(key, panel._identity(r, fp, raw, raw[::-1], clear))
        self.assertNotEqual(key, panel._identity(replace(r, smiles=r.smiles[::-1]), fp, raw, raw, clear))
        fp[0, -1, -1] ^= 1
        self.assertNotEqual(key, panel._identity(r, fp, raw, raw, clear))

    @staticmethod
    def _scan(fp, threads, *, sample=False):
        a = np.empty((len(fp), 12, 2117, 11), "f4")
        b = np.empty((len(fp), 2117, 3, 15), "f4")
        a[:] = fp[:, :1, :1, None]
        b[:] = fp[:, :1, :1, None] * 2
        return a, b, 1 if sample else None

    def test_scan_reuse_reorders_duplicates_and_rescans_unseen_rows(self):
        fp = np.zeros((3, 5, 256), "u1")
        fp[:, 0, 0] = [1, 2, 3]
        x = fp[[2, 0]]
        a, b, _ = self._scan(x, 1)
        shared = panel._Reuse("signed", [("signed", x, a, b)])
        query = fp[[0, 1, 0, 2]]
        seen = []

        def compute(arr, threads, **kw):
            seen.extend(arr[:, 0, 0])
            return self._scan(arr, threads, **kw)

        actual = shared.read(compute, query, 1)
        self.assertEqual(seen, [2])
        self.assertEqual(shared.hits, 3)
        for got, ref in zip(actual, self._scan(query, 1), strict=True):
            np.testing.assert_array_equal(got, ref)
        self.assertEqual(shared.read(compute, query, 1, sample=True)[2], 1)
        self.assertEqual(len(seen), 5)
        self.assertEqual(shared.hits, 3)

    def test_stale_conflicting_or_invalid_scan_is_rejected(self):
        fp = np.zeros((1, 5, 256), "u1")
        a, b, _ = self._scan(fp, 1)
        packet = ("signed", fp, a, b)
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            panel._Reuse("different", [packet])
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            panel._Reuse("signed", [packet, ("signed", fp, a + 1, b)])
        a[0, 0, 0, 1] = np.nan
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            panel._Reuse("signed", [packet])

    def test_signature_includes_array_shape_representation_and_values(self):
        a = np.zeros((2, 3), "u1")
        ref = panel._signature(SimpleNamespace(arrays=(a,)))
        for b in (a.T.copy(), a.view("i1"), a + 1):
            self.assertNotEqual(ref, panel._signature(SimpleNamespace(arrays=(b,))))

    def test_cache_requires_an_external_digest_before_loading_native_code(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "manifest.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "receipt"):
                with panel.gallery_cache(root, "0" * 64, profile=root):
                    self.fail("Unverified cache was loaded.")
            with self.assertRaisesRegex(ValueError, "independently"):
                with panel.gallery_cache(root, None, profile=root):
                    self.fail("Missing digest was accepted.")

    def test_windows_large_joint_uses_the_reference_geometry_and_restores_it(self):
        def original(size, *, compiled=None):
            return compiled

        origin = SimpleNamespace(geometry=original)
        models = SimpleNamespace(app=SimpleNamespace(origin=origin))
        req = SimpleNamespace(size=160, mode="Joint Prediction")
        with patch.object(panel.sys, "platform", "win32"):
            with self.assertRaisesRegex(ValueError, "test failure"):
                with panel._geometry(models, req):
                    self.assertIs(origin.geometry(160), False)
                    raise ValueError("test failure")
            self.assertIs(origin.geometry, original)
            req.size = 128
            with panel._geometry(models, req):
                self.assertIs(origin.geometry, original)

    def test_response_reuses_margins_but_reselects_accessions(self):
        from research.phase19.response import chemistry

        response = FastResponse.__new__(FastResponse)
        scores = np.array([[1.25, -.375]], dtype="f4")
        proc = SimpleNamespace(stdin=BytesIO(), stdout=BytesIO(scores.tobytes()), poll=lambda: None)
        response._process = proc
        response.index = {"A": 0, "B": 1}
        response.clear_cache()
        with patch.object(chemistry, "encode", return_value=b"\0" * 1280):
            first = response.annotate(["CC"], [["A", "B"]])
            self.assertFalse(response.cache_hit)
            other = response.annotate(["CC"], [["B", "missing", "A"]])
            self.assertTrue(response.cache_hit)
        self.assertEqual(first, [[1.25, -.375]])
        self.assertEqual(other, [[-.375, None, 1.25]])
        self.assertEqual(len(proc.stdin.getvalue()), 1284)
        response.clear_cache()
        self.assertIsNone(response._scores)
        with patch.object(chemistry, "encode", return_value=b"\0" * 1280):
            with self.assertRaisesRegex(RuntimeError, "incomplete result"):
                response.annotate(["CC"], [["A"]])
