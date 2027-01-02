"""Public, asset-free tests for the optional Additional targets workspace."""
import hashlib
from io import BytesIO
import json
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest

from aigis.release import discovery
from aigis.release.prediction import configuration
from aigis.release.staging import LIFETIME, Staging


REQUEST = {"queries": [{"label": "Example", "compound": "CHEMBL809"}], "reviewed": True}
TOKEN = "A" * 48


class FixtureBank:
    def __init__(self):
        self.start = threading.Event()
        self.finish = threading.Event()

    def predict(self, installation, payload, progress, limit):
        progress("Checking target exclusions and evidence")
        self.start.set()
        if not self.finish.wait(5):
            raise RuntimeError("worker timeout")
        return b'{"results":[]}'


def request(app, path, payload=None, token=TOKEN, origin="http://127.0.0.1"):
    data = json.dumps(payload).encode() if payload is not None else b""
    env = {"PATH_INFO": path, "HTTP_HOST": "127.0.0.1", "REMOTE_ADDR": "127.0.0.1",
           "HTTP_ORIGIN": origin, "HTTP_AUTHORIZATION": "Bearer " + token,
           "REQUEST_METHOD": "POST" if data else "GET", "CONTENT_TYPE": "application/json",
           "CONTENT_LENGTH": str(len(data)), "wsgi.input": BytesIO(data)}
    status = []
    body = b"".join(app(env, lambda code, headers: status.append(int(code.split()[0]))))
    return status[0], json.loads(body)


class AdditionalTargets(unittest.TestCase):
    def app(self, bank=None):
        model = SimpleNamespace(established="agreement", reviewed=True, response=True)
        app = Staging(TOKEN, model, discovery=bank)
        self.addCleanup(app.close)
        return app

    def test_packaged_engine_and_desktop_binding(self):
        pins = discovery._index()
        self.assertIn("workspace/dice.cpp", pins["engine"])
        self.assertIn("worker.py", pins["engine"])
        discovery._check(discovery.ENGINE, pins["engine"])
        self.assertEqual(set(pins["evidence"]), {
            "established.npz", "mechanisms.json", "reasons.npz", "receipt.json", "reviewed.npz", "values.npz"
        })
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            settings = root / "aigis.json"
            files = {"installation": "both.json", "admission": "specialist.json", "runtime": "runtime.json"}
            for name in files.values():
                (root / name).touch()
            settings.write_text(json.dumps(files))
            self.assertIsNone(discovery.configured(settings))
            ordinary = configuration(settings)
            settings.write_text(json.dumps(dict(files, discovery="bank")))
            self.assertEqual(ordinary, configuration(settings))
            settings.write_text(json.dumps(dict(files, discovery="bank", evidence="supplement")))
            self.assertEqual(ordinary, configuration(settings))
            (root / "bank").mkdir()
            with self.assertRaises((ValueError, FileNotFoundError)):
                discovery.configured(settings)

    def test_unconfigured_workspace_and_access(self):
        app = self.app()
        self.assertNotIn("additional_targets", request(app, "/api/status")[1])
        path = "/api/discovery"
        self.assertEqual(request(app, path, REQUEST)[0], 409)
        self.assertEqual(request(app, path, REQUEST, token="")[0], 401)
        self.assertEqual(request(app, path, REQUEST, origin="https://example.invalid")[0], 403)
        self.assertEqual(request(app, path + "/" + "0" * 32 + "/result", token="")[0], 401)

    def test_validation_before_queueing(self):
        app = self.app(FixtureBank())
        measurement = dict(label="Example", accession="P48066", sign="active")
        panel = dict(comparable=True, endpoint="Ki", measurements=[measurement])
        for fields in (dict(path="other"), dict(reviewed=1), dict(queries=[]),
                       dict(queries=REQUEST["queries"] * 2), dict(queries=REQUEST["queries"] * 17),
                       dict(panel=panel), dict(panel=dict(panel, comparable=False)),
                       dict(queries=[dict(label="One", compound="a\tb")])):
            self.assertEqual(request(app, "/api/discovery", dict(REQUEST, **fields))[0], 400)
        self.assertFalse(app.jobs.jobs)
        valid = dict(REQUEST, queries=REQUEST["queries"] + [dict(label="Other", compound="CO")], panel=panel)
        self.assertEqual(discovery.validate(valid), valid)
        for updates in (dict(endpoint="other"), dict(measurements=[measurement] * 2),
                        dict(measurements=[dict(measurement, sign="unresolved")])):
            with self.assertRaises(ValueError):
                discovery.validate(dict(valid, panel=dict(panel, **updates)))

    def test_single_coverage_and_legacy_requests(self):
        from aigis.release.discovery.validation import tracks
        for value in ("established", "reviewed"):
            payload = dict(queries=REQUEST["queries"], coverage=value)
            self.assertEqual(tracks(discovery.validate(payload)), (value,))
        self.assertEqual(tracks(discovery.validate(REQUEST)), ("established", "reviewed"))
        self.assertEqual(tracks(discovery.validate(dict(REQUEST, reviewed=False))), ("established",))

    def test_discovery_coverage_is_separate_and_panel_only_updates_established(self):
        app = self.app(FixtureBank())
        self.assertEqual(request(app, "/api/status")[1]["discovery_coverage"], ["established", "reviewed"])
        rows = REQUEST["queries"] + [dict(label="Other", compound="CHEMBL3039528")]
        measured = dict(label="Other", accession="P48066", sign="active")
        panel = dict(comparable=True, endpoint="Ki", measurements=[measured])
        for invalid in (dict(coverage="both"), dict(coverage=""), dict(coverage=True),
                        dict(coverage=["established"]), dict(coverage="reviewed", panel=panel),
                        dict(coverage="established", reviewed=False), dict(coverage="reviewed", reviewed=True)):
            self.assertEqual(request(app, "/api/discovery", dict(queries=rows, **invalid))[0], 400)
        self.assertFalse(app.jobs.jobs)
        for endpoint in ("Ki", "Kd", "IC50"):
            payload = dict(coverage="established", queries=rows, panel=dict(panel, endpoint=endpoint))
            self.assertEqual(discovery.validate(payload), payload)

    def test_examples_are_stable_and_valid_labelled_inputs(self):
        path = Path(__file__).resolve().parents[1] / "examples/research/AIGIS_Additional_Targets.tsv"
        if not path.exists() and not (path.parents[2] / "pyproject.toml").exists():
            self.skipTest("Demo input belongs to the source distribution.")
        header, *lines = path.read_text(encoding="utf-8").splitlines()
        self.assertEqual(header, "label\tcompound")
        pairs = [line.split("\t") for line in lines]
        self.assertEqual(pairs, [["Aspirin", "CHEMBL25"], ["Sertraline", "CHEMBL809"],
                                 ["Telmisartan", "CHEMBL1017"], ["Imatinib", "CHEMBL941"],
                                 ["Captopril", "CHEMBL1560"]])
        rows = [dict(label=label, compound=compound) for label, compound in pairs]
        for coverage in ("established", "reviewed"):
            self.assertEqual(discovery.validate(dict(coverage=coverage, queries=rows))["queries"], rows)

    def test_job_isolation_expiry_and_download(self):
        bank = FixtureBank()
        app = self.app(bank)
        self.addCleanup(bank.finish.set)
        self.assertTrue(request(app, "/api/status")[1]["additional_targets"])
        code, job = request(app, "/api/discovery", REQUEST)
        self.assertEqual(code, 202)
        self.assertTrue(bank.start.wait(3))
        path = "/api/discovery/" + job["job"]
        self.assertEqual(request(app, path)[1]["state"], "running")
        self.assertEqual(request(app, path + "/result")[0], 404)
        self.assertEqual(request(app, "/api/discovery", REQUEST)[0], 429)
        self.assertEqual(request(app, "/api/jobs/" + job["job"])[0], 404)
        bank.finish.set()
        app.jobs.pool.submit(lambda: None).result(timeout=4)
        self.assertEqual(request(app, path)[1]["state"], "done")
        self.assertEqual(request(app, path + "/result"), (200, {"results": []}))
        app.jobs.jobs[job["job"]].ended = time.monotonic() - LIFETIME - 1
        self.assertEqual(request(app, path + "/result")[0], 404)

    def test_request_and_result_must_both_match_receipt(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            raw = b'{"results":[]}'
            src = json.dumps(REQUEST).encode()
            hashes = {k: hashlib.sha256(v).hexdigest() for k, v in
                      [("request.json", src), ("result.json", raw)]}
            (root / "sealed.json").write_text(json.dumps(dict(files=hashes)))
            (root / "result.json").write_bytes(raw)
            self.assertEqual(discovery._result(root, src, 100), raw)
            with self.assertRaises(ValueError):
                discovery._result(root, b"{}", 100)
            (root / "result.json").write_bytes(b"{}")
            with self.assertRaises(ValueError):
                discovery._result(root, src, 100)


if __name__ == "__main__":
    unittest.main()
