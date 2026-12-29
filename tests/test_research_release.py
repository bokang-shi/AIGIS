"""Public package, request, asset-audit and read-only staging checks. No private models."""
from contextlib import contextmanager, redirect_stdout, redirect_stderr
import copy
from http.client import HTTPConnection
from io import StringIO
import json
import os
from pathlib import Path
import secrets
import tempfile
from threading import Thread
import unittest
from unittest.mock import patch

from aigis.release import cli, contracts, historical, installation, staging
from research.phase20.interface import (
    INDEPENDENT, JOINT, checked_json, digest, encode, write_new,
)


def samples():
    return checked_json((installation.HERE / "examples.json").read_bytes())


class Release(unittest.TestCase):
    def test_wheel_source_closure_and_historical_reconstruction(self):
        info = installation.check_sources()
        pins = installation.index("engine.json", installation.ENGINE)["files"]
        self.assertEqual(info["files"], len(pins))
        self.assertIn("research/phase20/native/chemical_matrix20.cpp", pins)
        self.assertIn("research/phase20/joint/two_step20.py", pins)
        self.assertFalse(any("test_" in name for name in pins))
        with redirect_stdout(StringIO()):
            self.assertEqual(historical.main(["check"]), 0)

    def test_archived_example_receipts_and_comparable_fields(self):
        base = Path(__file__).resolve().parents[1] / "examples/research"
        if not base.is_dir():
            self.skipTest("Examples live in the source distribution.")
        proof = checked_json((base / "outputs/verification.json").read_bytes())["examples"]
        self.assertEqual(set(proof), set(samples()))
        results = {}
        for name, item in proof.items():
            source = base / (name + ".json")
            folder = base / "outputs" / name
            data, req = contracts.read_request(source)
            self.assertEqual(data, samples()[name])
            self.assertEqual(contracts.verify(folder, req)["kind"], "predictions")
            self.assertEqual(installation.file_sha(folder / "complete.json"), item["receipt_sha256"])
            result = checked_json((folder / "predictions.json").read_bytes())
            rows = result["results"]
            self.assertEqual(len(rows), item["issued"])
            positions = [[r["query_id"], [t["accession"] for t in r["targets"]]] for r in rows]
            self.assertEqual(digest(contracts._compact(positions).encode()), item["ranking_sha256"])
            results[name] = rows
        changed = added = 0
        for normal, selective in zip(results["library"], results["selective-response"], strict=True):
            old = [t["accession"] for t in normal["targets"]]
            new = [t["accession"] for t in selective["targets"]]
            self.assertEqual(old[:3], new[:3])
            changed += sum(a != b for a, b in zip(old, new))
            added += len(set(new) - set(old))
        self.assertEqual((changed, added), (19, 5))

    def test_receipt_cannot_bind_different_query_identifiers(self):
        base = Path(__file__).resolve().parents[1] / "examples/research/outputs/single"
        if not base.is_dir():
            self.skipTest("Examples live in the source distribution.")
        request = contracts.parse(samples()["single"])
        result = checked_json((base / "predictions.json").read_bytes())
        # Forge a same-release export so that row binding is the only changed invariant.
        result["release"] = contracts.__version__
        result["status"][0]["query_id"] = result["results"][0]["query_id"] = "other"
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "changed"
            contracts._commit(folder, contracts.exports(result), "predictions", request)
            with self.assertRaisesRegex(ValueError, "different input rows"):
                contracts.verify(folder, request)

    def test_support_matrix(self):
        data = samples()["library"]
        self.assertEqual(len(contracts.PROFILES), 7)
        for coverage, mode, objective in contracts.PROFILES:
            with self.subTest(coverage=coverage, mode=mode, objective=objective):
                request = contracts.parse(dict(data, coverage=coverage, mode=mode, objective=objective))
                self.assertEqual(request.size, 6)
                self.assertEqual(request.mode, mode)
        for override in (dict(coverage="reviewed", objective="selective"), dict(response="true"),
                         dict(objective="recovery"), dict(coverage="all"), dict(mode="joint"),
                         dict(threads=12), dict(assets="/tmp"), dict(ranking_build="registered"),
                         dict(bridge="input.npz"), dict(receipt_sha256="a" * 64)):
            with self.assertRaises(ValueError):
                contracts.parse(dict(data, **override))

    def test_identity_validation_and_limits(self):
        sample = samples()["single"]
        for smiles in ("", " ", "CCO.CC", "[CH3:1]O", "*", "?", "[H][H]", "C\nC",
                       "C" * (contracts.MAX_SMILES + 1)):
            with self.assertRaises(ValueError):
                contracts.parse(dict(sample, queries=[dict(query_id="X", smiles=smiles)]))
        q = [{"query_id": f"q{i}", "smiles": "CCO"} for i in range(contracts.MAX_QUERIES)]
        self.assertEqual(contracts.parse(dict(sample, queries=q)).size, 512)
        for rows in (q + [{"query_id": "last", "smiles": "CCC"}], q[:1] * 2,
                     [{"query_id": "=formula", "smiles": "CC"}]):
            with self.assertRaises(ValueError):
                contracts.parse(dict(sample, queries=rows))
        q[1]["smiles"] = "OCC"
        with self.assertRaises(ValueError):
            contracts.parse(dict(sample, mode=JOINT, queries=q[:2]))
        with self.assertRaises(ValueError):
            checked_json(b'{"queries":[],"queries":[]}')
        with self.assertRaises(ValueError):
            checked_json(b'{"value":NaN}')

    def test_cli_examples_and_verification(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            base = Path(tmp)
            for name, sample in samples().items():
                source, folder = base / (name + ".json"), base / name
                self.assertEqual(cli.main(["example", name, str(source)]), 0)
                self.assertEqual(checked_json(source.read_bytes()), sample)
                self.assertEqual(cli.main(["prepare", str(source), str(folder)]), 0)
                self.assertEqual(cli.main(["verify", str(folder), "--request", str(source)]), 0)
                self.assertEqual(cli.main(["prepare", str(source), str(folder)]), 2)
                self.assertEqual(cli.main(["example", name, str(source)]), 2)
                with self.assertRaises(ValueError):
                    contracts.verify(folder, contracts.parse(dict(sample, response=not sample["response"])))
                (folder / "queries.smi").write_bytes(b"CC\n")
                self.assertEqual(cli.main(["verify", str(folder)]), 2)
            private = base / "deployment.json"
            self.assertEqual(cli.main(["configure", str(private), "--home", str(base)]), 0)
            self.assertEqual(installation.Installation.read(private).groups, ("established", "kernel", "agreement"))
            self.assertEqual(cli.main(["check", "--installation", str(private)]), 2)
            if os.name == "posix":
                self.assertEqual(private.stat().st_mode & 0o777, 0o600)

    def test_malformed_operator_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            for kwargs in (dict(threads=True), dict(threads=0), dict(threads=9), dict(established=None),
                           dict(established="research"), dict(response=True), dict(reviewed=1)):
                with self.assertRaises(ValueError):
                    installation.Installation.at_home(Path(tmp), **kwargs)
            operator = installation.Installation.at_home(Path(tmp))
            for name in ("XX/../file", "XX//file", r"XX/..\outside", "XX/C:/bad"):
                with self.assertRaises(ValueError):
                    operator.path(name)
            with self.assertRaises(ValueError):
                operator.accepts(contracts.parse(samples()["reviewed"]))
            with self.assertRaises(ValueError):
                operator.accepts(contracts.parse(samples()["selective-response"]))
            with patch.dict(os.environ, {"THREADS": "1"}):
                with self.assertRaises(ValueError):
                    operator.worker_env(Path(tmp))

    def test_manifest_children_are_assets_and_do_not_define_new_roots(self):
        # An inner offer_release/manifest.json is a model input with its own schema.
        with tempfile.TemporaryDirectory() as tmp:
            op = installation.Installation.at_home(Path(tmp))
            label = "XVIII/publication/bundles/broad-example/manifest.json"
            root = op.path(label)
            relative = "assets/models/offer_release/manifest.json"
            child = root.parent / relative
            child.parent.mkdir(parents=True)
            write_new(child, encode({"models": [], "release": "example"}))
            write_new(root, encode(dict(files={relative: {"sha256": installation.file_sha(child)}})))
            inventory = {}
            op._walk(label, installation.file_sha(root), inventory)
            self.assertEqual(len(inventory), 2)
            child.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                op._walk(label, installation.file_sha(root), {})

    def test_private_restore_list_is_relative_nul_separated_and_scoped(self):
        with tempfile.TemporaryDirectory() as tmp:
            op = installation.Installation.at_home(Path(tmp))
            labels = ["XX/data/item with spaces.json", "WORK/models/data.npy"]
            for label in labels:
                path = op.path(label)
                path.parent.mkdir(parents=True)
                path.write_bytes(b"small")
            data = dict(groups=list(op.groups), assets_sha256=installation.ASSETS, files=dict.fromkeys(labels))
            expected = (b"phase17-cx3-20261221/models/data.npy" + bytes([0]) +
                        b"phase20-20261228/data/item with spaces.json" + bytes([0]))
            self.assertEqual(op.files_from(data), expected)
            with self.assertRaises(ValueError):
                op.files_from(dict(data, groups=["reviewed"]))
            with self.assertRaises(ValueError):
                op.files_from(dict(data, files={"XX/../elsewhere": None}))
            with self.assertRaises(ValueError):
                changed = installation.Installation({**op.roots, "XIX": str(Path(tmp).resolve())})
                changed.files_from(data)

    def test_selective_explanation_uses_the_same_priority_as_the_selector(self):
        try:
            import numpy as np
            from scipy.special import log_expit
            from aigis.release.established import _select
        except ModuleNotFoundError as e:
            self.skipTest(str(e))
        axis = np.arange(2117)
        fp = np.zeros((1, 5, 256), dtype="u1")
        offers = np.arange(112)[None]
        initial = np.array([[1000, 1002, 1003, 0, 1, 2, 3, 4, 5, 6]])
        scores = np.linspace(4, -7, 112, dtype="f4")[None]
        active = np.full((1, len(axis)), .28, dtype="f4")
        weak = np.linspace(.30001, .393, len(axis), dtype="f4")[None]
        class Search:
            def similarities(self, fingerprint, mask):
                return active, weak
        order, info = _select(axis, fp, offers, scores, initial, Search())
        np.testing.assert_array_equal(order[:, :3], initial[:, :3])
        penalty = 1.6 * np.minimum(np.clip((weak - .24) / .26, 0, 1), np.clip((weak - active) / .15, 0, 1))
        for col, (priority, fields) in enumerate(info[0]):
            if col < 3:
                self.assertIsNone(priority)
            else:
                target = order[0, col]
                expected = log_expit(float(scores[0, fields["slot"] - 1])) - penalty[0, target]
                self.assertEqual(priority, float(expected))

    def test_warm_session_scope_and_explicit_choice(self):
        from aigis.release import session
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            cpu = installation.Installation.at_home(tmp)
            response = installation.Installation.at_home(tmp, response=True, auxiliary_python=str(tmp.resolve()))
            with self.assertRaises((ValueError, RuntimeError)):
                session.Session(response)
            with self.assertRaises(ValueError):
                staging.Staging(secrets.token_urlsafe(32), None, warm=True)
            with self.assertRaises(ValueError):
                session.batch([], tmp / "empty", tmp / "invalid")
            self.assertFalse(cli.parser().parse_args(["serve", "--installation", "cpu.json"]).warm)
            args = cli.parser().parse_args(["batch", "series", "1.json", "2.json", "--installation", "cpu.json"])
            self.assertEqual(args.requests, [Path("1.json"), Path("2.json")])
            if os.name in ("posix", "nt"):
                inp = tmp / "input.json"
                inp.write_bytes(encode(samples()["reviewed"]))
                with session.Session(cpu) as resident:
                    with self.assertRaises(ValueError):
                        resident.predict(inp, tmp / "unsupported")
                    self.assertIsNone(resident._open)
                inp.write_bytes(encode(samples()["single"]))
                with self.assertRaises(RuntimeError):
                    resident.predict(inp, tmp / "closed")
            else:
                with self.assertRaises(RuntimeError):
                    session.Session(cpu)

    def test_agreement_inventory_keeps_the_original_installation_separate(self):
        data = installation.index("experimental.json", installation.AGREEMENT_ASSETS)
        self.assertEqual(len(data["files"]), 24)
        self.assertEqual(data["rounds"], 165)
        self.assertEqual(data["configuration"], "negative__fusion")
        self.assertEqual(installation.file_sha(installation.HERE / "experimental.py"),
                         installation.AGREEMENT_SOURCE)
        with tempfile.TemporaryDirectory() as temp:
            home = Path(temp)
            original = installation.Installation.at_home(home)
            trial = installation.Installation.at_home(home, established="agreement")
            self.assertEqual(original.established, "kernel")
            self.assertNotIn("XXII", original.roots)
            self.assertEqual(trial.groups, ("established", "kernel", "agreement"))
            self.assertEqual(Path(trial.roots["XXII"]), home.resolve() / installation.AGREEMENT_ROOT)
            with self.assertRaises(ValueError):
                installation.Installation(original.roots, established="agreement")
            with self.assertRaises(ValueError):
                installation.Installation(trial.roots, established="kernel")
            for path in data["files"]:
                self.assertTrue(trial.path("XXII/" + path).is_relative_to(Path(trial.roots["XXII"])))
            with local_client(trial) as call:
                self.assertEqual(checked_json(call("/api/status")[2])["established_model"], "agreement")
                invalid = dict(samples()["single"], established_model="kernel")
                self.assertEqual(call("/api/jobs", invalid)[0], 400)

    def test_agreement_changes_only_the_selected_ensemble_instance(self):
        from types import SimpleNamespace
        try:
            import numpy as np
            from aigis.release import experimental
        except ModuleNotFoundError as error:
            self.skipTest(str(error))

        class Unit:
            def current_iteration(self):
                return 180

            def num_feature(self):
                return 213

            def predict(self, x, **kwargs):
                return np.full(len(x), .5, dtype="f8")

        initial, other = Unit(), Unit()
        molecular = SimpleNamespace(members={0: ("frequency", {"assigned": initial, "other": other})})
        chooser = SimpleNamespace(models={0: {"reports": initial, "other": other}})
        with tempfile.TemporaryDirectory() as home, patch.object(experimental, "_read", return_value=Unit()):
            changed = experimental.molecular(molecular, Path(home))
            new = experimental.contacts(chooser, Path(home))
        self.assertIs(molecular.members[0][1]["assigned"], initial)
        self.assertIs(chooser.models[0]["reports"], initial)
        self.assertIsNot(changed.members[0][1]["assigned"], initial)
        self.assertIsNot(new.models[0]["reports"], initial)
        self.assertIs(new.models[0]["other"], other)
        self.assertIs(changed.members[0][1]["other"], other)
        fields = np.ones((2, 213), dtype="f4")
        head = changed.members[0][1]["assigned"]
        q = np.float32(1 / (1 + np.exp(-.5)))
        logit = lambda v: np.log(v) - np.log1p(-v)
        a = .65 * .5 + .35 * logit(q * q) - 1.3 * q
        b = logit((2 * q * q + q) / 3)
        expected = .5 * (a + b) + .21 * np.log(q)
        np.testing.assert_allclose(head.predict(fields, num_threads=1, raw_score=True), expected, atol=1.e-6)
        trust = new.models[0]["reports"].predict(fields[:, :96], num_threads=1)
        np.testing.assert_allclose(trust, .5 * (.45 + .55 * .5), atol=1.e-6)
        with self.assertRaises(ValueError):
            head.predict(fields[:, :212], num_threads=1, raw_score=True)
        with self.assertRaises(ValueError):
            new.models[0]["reports"].predict(fields[:, :95], num_threads=1)

    def test_agreement_examples_preserve_the_underlying_inputs(self):
        base = Path(__file__).resolve().parents[1] / "examples/research"
        if not base.is_dir():
            self.skipTest("Examples live in the source distribution.")
        evidence = checked_json((base / "agreement/verification.json").read_bytes())["examples"]
        self.assertEqual(set(evidence), {"single", "library", "selective-response"})
        for name, proof in evidence.items():
            ref = base / "agreement" / name
            request = contracts.read_request(base / (name + ".json"))[1]
            contracts.verify(ref, request)
            self.assertEqual(installation.file_sha(ref / "complete.json"), proof["receipt_sha256"])
            candidate = checked_json((ref / "predictions.json").read_bytes())
            base_result = checked_json((base / "outputs" / name / "predictions.json").read_bytes())
            self.assertEqual(candidate["status"], base_result["status"])
            self.assertEqual(candidate["request_sha256"], base_result["request_sha256"])
            self.assertEqual(candidate["provenance"]["procedure"], "candidate-agreement")
            self.assertEqual(candidate["provenance"]["agreement_source"], installation.AGREEMENT_SOURCE)
            self.assertEqual(candidate["provenance"]["agreement_weights"], installation.AGREEMENT_ASSETS)
            self.assertTrue(all(row["applied"].startswith("agreement_") for row in candidate["results"]))

    def test_historical_bounds(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "sample.json"
            data = samples()
            for bad in (data["reviewed"], data["selective-response"], dict(data["single"], response=True),
                        dict(data["single"], queries=[dict(query_id=f"t{i}", smiles="CCO") for i in range(161)])):
                source.write_bytes(encode(bad))
                with self.assertRaises(ValueError):
                    historical._request(source)
            source.write_bytes(encode(data["library"]))
            _, req = historical._request(source)
            self.assertEqual(req.size, 6)
            proof = {"labels": 0, "molecules": 6, "roles": {"frozen": {}},
                     "key": {"paired": False, "source": digest(req.molecules()), "held_role": 0}}
            write_new(source.parent / "receipt.json", encode(proof))
            with self.assertRaises(ValueError):
                historical._check_receipt(req, source.parent, digest(encode(proof)))


@contextmanager
def local_client(deployment=None, *, provider=None):
    token = secrets.token_urlsafe(32)
    with staging.local_server(0, token, deployment, provider=provider) as server:
        thread = Thread(target=server.serve_forever, args=(.05,), daemon=True)
        thread.start()

        def fetch(path, body=None, authenticated=True, **extra):
            headers = {"Authorization": "Bearer " + token} if authenticated else {}
            if body is not None:
                headers["Content-Type"] = "application/json"
                if type(body) is not bytes:
                    body = encode(body)
            with_http = HTTPConnection("127.0.0.1", server.server_port, timeout=8)
            try:
                with_http.request("POST" if body is not None else "GET", path,
                                  body=body, headers={**headers, **extra})
                resp = with_http.getresponse()
                return resp.status, dict(resp.getheaders()), resp.read()
            finally:
                with_http.close()
        try:
            yield fetch
        finally:
            server.shutdown()
            thread.join(timeout=2)


class PrivateWeb(unittest.TestCase):
    def test_authentication_profiles_static_files_and_chemistry(self):
        with local_client() as call:
            for url in staging.ASSETS:
                status, headers, value = call(url, authenticated=False)
                self.assertEqual(status, 200)
                self.assertIn("frame-ancestors 'none'", headers["Content-Security-Policy"])
                self.assertTrue(value)
            self.assertEqual(call("/api/status", authenticated=False)[0], 401)
            self.assertEqual(call("/api/status", Origin="http://example.org")[0], 403)
            self.assertEqual(call("/api/status", Host="example.org")[0], 403)
            self.assertEqual(call("/api/status?token=not-accepted")[0], 403)
            status, headers, value = call("/api/status")
            self.assertEqual(status, 200)
            self.assertEqual(headers["Cache-Control"], "no-store")
            self.assertEqual(checked_json(value)["available"], [])
            self.assertEqual(len(checked_json(value)["profiles"]), 7)
            data = samples()["library"]
            self.assertEqual(call("/api/jobs", data)[0], 409)
            self.assertEqual(call("/api/jobs", dict(data, threads=8))[0], 400)
            valid = checked_json(call("/api/prepare", data)[2])
            self.assertEqual(valid["distinct"], 6)
            status, headers, png = call("/api/structure", dict(smiles="CCO"))
            self.assertEqual(status, 200)
            self.assertEqual(headers["Content-Type"], "image/png")
            self.assertEqual(png[:8], b"\x89PNG\r\n\x1a\n")
            self.assertEqual(call("/api/structure", dict(smiles="CCO.CC"))[0], 400)
            self.assertEqual(call("/api/prepare", b'{"queries": [], "queries":[]}')[0], 400)
            self.assertEqual(call("/api/jobs/abcd/../../secrets")[0], 404)

    def test_scheduler_binding_and_failure_redaction(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {}, clear=False):
            os.environ.pop("PBS_JOBID", None)
            op = installation.Installation.at_home(Path(tmp))
            with patch.object(staging, "predict", side_effect=ValueError("private secrets")), local_client(op) as call:
                self.assertEqual(checked_json(call("/api/status")[2])["available"], ["established"])
                self.assertEqual(call("/api/jobs", samples()["reviewed"])[0], 409)
                self.assertEqual(call("/api/jobs", samples()["selective-response"])[0], 400)
                code, _, reply = call("/api/jobs", samples()["single"])
                self.assertEqual(code, 202)
                key = checked_json(reply)["id"]
                self.assertRegex(key, r"^[0-9a-f]{32}$")
                for _ in range(100):
                    status = checked_json(call("/api/jobs/" + key)[2])
                    if status["state"] == "failed":
                        break
                self.assertEqual(status, {"state": "failed", "downloads": []})
                self.assertEqual(call("/api/jobs/" + key + "/targets.tsv")[0], 404)

    def test_schema_rejects_unavailable_margins(self):
        row = {"query_id": "m", "identity_alert": True, "applied": "historical", "evidence": {},
               "targets": [{"rank": j + 1, "accession": f"P{j:05}", "evidence": {},
                            **dict.fromkeys(contracts.SCORES), "response_margin": None,
                            "response_status": "overlap_guard"} for j in range(10)]}
        profile = dict(mode=INDEPENDENT, coverage="reviewed", objective="balanced", response=True,
                       request_sha256="a" * 64, canonical_input_sha256="b" * 64, submitted=1)
        result = dict(profile, catalogue=20429, schema=contracts.SCHEMA, release=contracts.__version__,
                      architecture="1.0", development=True, response_model="shift_odds",
                      engine_sha256=installation.ENGINE, assets_sha256=installation.ASSETS,
                      score_semantics=contracts.EVIDENCE, results=[row],
                      status=[{"query_id": "m", "state": "issued_with_alert"}])
        contracts._validate(result, profile)
        for change in (dict(response_margin=1.0), dict(rank=2), dict(response_status="available"),
                       dict(retrieval_score=0.0), dict(accession="P00002")):
            invalid = copy.deepcopy(result)
            invalid["results"][0]["targets"][0].update(change)
            with self.assertRaises(ValueError):
                contracts._validate(invalid, profile)


class ScheduledRelease(unittest.TestCase):
    def test_preparation_has_no_scheduled_path(self):
        with local_client() as call:
            self.assertEqual(call("/api/provider", samples()["single"])[0], 409)
            self.assertEqual(call("/api/provider", samples()["single"], authenticated=False)[0], 401)
            self.assertEqual(checked_json(call("/api/status")[2])["provider_routes"], [])

    def test_routing_before_execution(self):
        from dataclasses import replace
        from aigis.release.provider import method
        one, six = [contracts.parse(samples()[k]) for k in ("single", "library")]
        self.assertEqual(method(one), "independent")
        self.assertEqual(method(six), "joint")
        self.assertEqual(method(contracts.parse(samples()["reviewed"])), "reviewed")
        for n, expected in ((22, "joint"), (23, "atom22"), (28, "atom22"), (29, "community")):
            texts = tuple("C" * k for k in range(1, n + 1))
            self.assertEqual(method(replace(six, smiles=texts + texts)), expected)
        for bad in (replace(one, response=True), replace(one, objective="selective"),
                    replace(one, ids=("x",) * 161, smiles=("CC",) * 161)):
            with self.assertRaises(ValueError):
                method(bad)

    def test_private_driver_and_rank_protection(self):
        from aigis.release.provider import Provider, historical_result
        single = samples()["single"]
        req = contracts.parse(single)
        parent = [f"P{i:05d}" for i in range(10)]
        order = [parent[0], *parent[:0:-1]]
        row = dict(query_id=req.ids[0], status="eligible", parent=parent, targets=order)
        packet = dict(schema="aigis-h-provider-v1", method="independent",
                      request_sha256=req.raw_sha256, proof_sha256="b" * 64, results=[row])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            request, driver, config = root / "input.json", root / "driver.py", root / "operator.json"
            write_new(request, encode(single))
            driver.write_text("import sys, pathlib\nassert sys.argv[1]=='independent'\n"
                              f"pathlib.Path(sys.argv[3]).write_bytes({encode(packet)!r})\n", encoding="utf8")
            write_new(config, encode(dict(driver=str(driver), sha256=installation.file_sha(driver),
                                          routes=["historical"])))
            runner = Provider.read(config)
            with self.assertRaises(ValueError):
                runner.accepts(contracts.parse(samples()["reviewed"]))
            folder = root / "predicted"
            runner.predict(request, folder)
            contracts.verify(folder, req)
            issued = checked_json((folder / "predictions.json").read_bytes())
            targets = issued["results"][0]["targets"]
            self.assertEqual([t["accession"] for t in targets], order)
            self.assertTrue(all(t[k] is None for k in contracts.SCORES for t in targets))
            self.assertEqual(targets[1]["evidence"]["parent_rank"], 10)
            targets[1]["ranking_score"] = 0.5
            with self.assertRaises(ValueError):
                contracts.deliver(issued, req, root / "fabricated")
            driver.write_text("raise RuntimeError()", encoding="utf8")
            with self.assertRaises(ValueError):
                runner.predict(request, root / "mutated")
            for invalid in (parent[::-1], parent[:-1] + ["P99999"], parent[:-1] + parent[:1]):
                with self.assertRaises(ValueError):
                    historical_result(req, dict(packet, results=[dict(row, targets=invalid)]))
            for invalid in (dict(packet, request_sha256="f" * 64),
                            dict(packet, results=[dict(row, status="overlap_guard")])):
                with self.assertRaises(ValueError):
                    historical_result(req, invalid)
            guard = dict(row, parent=[], targets=[], status="overlap_guard")
            result = historical_result(req, dict(packet, results=[guard]))
            contracts.deliver(result, req, root / "withheld")
            contracts.verify(root / "withheld", req)
            self.assertFalse(result["results"])
            with local_client(installation.Installation.at_home(root), provider=runner) as call:
                status = checked_json(call("/api/status")[2])
                self.assertEqual(status["provider_routes"], ["historical"])
                self.assertEqual(call("/api/provider", dict(single, driver=str(driver)))[0], 400)
                self.assertEqual(call("/api/provider", dict(single, response=True))[0], 400)

    def test_biology_location_is_operator_bound(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            model = installation.Installation.at_home(root, established="agreement")
            old = dict(model.roots)
            del old["BIO"]
            for op in (model, installation.Installation(old, established="agreement")):
                with patch.dict(os.environ, BIO="inherited"):
                    env = op.worker_env(root)
                self.assertEqual(Path(env["BIO"]), root / installation.BIOLOGY_ROOT)
                self.assertEqual(op.path("BIO/inputs/biology.npz"), Path(env["BIO"]) / "inputs/biology.npz")


if __name__ == "__main__":
    unittest.main()
