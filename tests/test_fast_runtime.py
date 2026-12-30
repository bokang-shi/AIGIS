"""Small workstation tests. No fitted material, user input, CUDA or network."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from aigis.release import fast_runtime as rt
from aigis.release.fast_install import bind
from aigis.release.fast_order import Order
from aigis.release.fast_overlap import COLUMNS, Capture, receive
from aigis.release.installation import file_sha
from aigis.release.prediction import configuration
from aigis.release.contracts import parse


class Bindings(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.h = Path(tmp.name)
        self.inputs = [self.h / x for x in ("settings", "prior")]
        for dest in self.inputs:
            dest.write_bytes(b"{}")
        self.records = {}
        for kind, item in rt.MEMBERS.items():
            location = self.h / kind
            source = location / item if item else location
            source.parent.mkdir(exist_ok=True, parents=True)
            source.write_bytes(kind.encode())
            self.records[kind] = {"path": str(location), "sha256": file_sha(source)}

    def test_roundtrip(self):
        config = bind(*self.inputs, self.records, self.h)
        settings, prior, runtime = configuration(config)
        cache = rt.Cache.load(runtime, settings, prior)
        self.assertEqual(cache.reviewed_options()["cache_sha256"], self.records["reviewed"]["sha256"])
        cache.check()
        (self.h / "projection").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            cache.check()
        with self.assertRaises(ValueError):
            rt.Cache.load(runtime, settings, prior)
        with self.assertRaises(FileExistsError):
            bind(*self.inputs, self.records, self.h)

    def test_history_binding(self):
        source = self.h / "receiver/history/manifest.json"
        source.parent.mkdir()
        source.write_bytes(b"history")
        self.records["receiver"].update(history=True, sha256=file_sha(source))
        del self.records["reviewed"]
        config = bind(*self.inputs, self.records, self.h)
        settings, prior, runtime = configuration(config)
        cache = rt.Cache.load(runtime, settings, prior)
        self.assertEqual(cache.reviewed_options(), {"optimized": True})
        self.assertEqual(cache.records["receiver"]["member"], "history/manifest.json")
        prior.write_bytes(b'{"different":true}')
        with self.assertRaises(ValueError):
            rt.Cache.load(runtime, settings, prior)

    def test_missing_component(self):
        del self.records["encoder"]
        with self.assertRaises(ValueError):
            bind(*self.inputs, self.records, self.h)
        self.assertFalse((self.h / "aigis.json").exists())

    def test_original_installation(self):
        config = self.h / "frozen.json"
        config.write_text(json.dumps(dict(installation="settings", admission="prior")))
        self.assertEqual(configuration(config), (*self.inputs, None))


class Recent(unittest.TestCase):
    @patch("aigis.release.admission.startup_budget", return_value=True)
    @patch("aigis.release.admission.extract", side_effect=lambda result, req: result)
    def test_bounded_ledger(self, extract, budget):
        model = SimpleNamespace(check=lambda: None,
                                propose=lambda data, req, **kw: dict(basis="learned", ids=req.ids))
        admission = rt._Recent(model)
        admission.LIMIT = 2

        def request(identifier, **opts):
            packet = dict(coverage="established", mode="Independent Prediction", objective="balanced",
                          queries=[dict(query_id=identifier, smiles="CCO")], response=False)
            packet.update(opts)
            return admission(packet, parse(packet))

        result = request("a")
        self.assertIs(result, request("a", objective="selective", response=True))
        request("b")
        self.assertIs(result, request("a"))
        request("c")
        self.assertEqual(extract.call_count, 3)
        request("b")
        self.assertEqual(extract.call_count, 4)
        with patch("aigis.release.fast_runtime.monotonic", return_value=1.e30):
            admission.expire()
        request("c")
        self.assertEqual(extract.call_count, 5)
        admission.clear()
        self.assertFalse(admission.recent)
        self.assertIsNone(admission.last)
        admission.ready = False
        self.assertEqual(request("c"), {"basis": "memory_budget"})


class Overlap(unittest.TestCase):
    def test_reuse_rescreens_and_reorders(self):
        order = Order(None)
        order.scores = {}
        order.gallery = SimpleNamespace(authorize=lambda fp, clear: clear, eligible=np.arange(3))
        array = np.arange(18).reshape(3, 3, 2)
        bits = np.arange(3).reshape(3, 1)
        order._offer = lambda *a, **kw: SimpleNamespace(positions=np.arange(3), raw=array, names=("x", "y"))
        order._shared_offer(bits, np.ones(3, bool), native=True)
        order._offer = lambda *a, **kw: self.fail("unnecessary second read")
        actual = order._shared_offer(bits[::-1], np.array([True, False, True]))
        np.testing.assert_array_equal(actual.raw, array[[2, 0]])
        np.testing.assert_array_equal(actual.positions, [0, 2])

    def test_prior_cast_and_restore(self):
        rng = np.random.default_rng(532)
        values = rng.normal(size=(4, 2, 2117, len(COLUMNS))).astype("f")
        model = SimpleNamespace(eligible=np.arange(2117),
                                digests={str(k): dict.fromkeys(COLUMNS, str(k)) for k in range(4)})

        def get(k, name):
            def predict(*a, **kw):
                return values[k, :, :, COLUMNS.index(name)].ravel().astype("d")
            return SimpleNamespace(predict=predict)

        model = type("Model", (), {"get": staticmethod(get), **vars(model)})()

        def priors(bits):
            for name in COLUMNS:
                for k in range(4):
                    model.get(k, name).predict(None)
            return values.astype("f2")

        session = SimpleNamespace(service=SimpleNamespace(post=model), priors=priors)
        capture = Capture(session)
        capture.rows = {}
        bits = rng.integers(0, 256, (2, 5, 256), "u1")
        table = session.priors(bits)
        self.assertNotIn("get", vars(model))
        expected = values.mean(0, dtype="f").astype("f2")
        self.assertFalse(np.array_equal(expected, table.mean(0, dtype="f").astype("f2")))
        meta = capture.export([x.tobytes() for x in bits])
        np.testing.assert_array_equal(meta["posterior"], expected)
        code = capture.signature
        block = ("source", bits, None, None, code, meta["valid"], meta["posterior"])
        self.assertEqual(len(receive([block])[2]), 2)
        with self.assertRaises(ValueError):
            receive([block, block])


if __name__ == "__main__":
    unittest.main()
