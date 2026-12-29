"""Offline contract regression tests. No private inputs, weights or benchmark data."""
from __future__ import annotations

import copy
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest

from .__main__ import deliver, response_model
from .backends import (CPU, CONTRACT, MOLECULAR, PEER_GRAPH, REVIEWED_BUNDLES, reviewed,
                       reviewed_rows, validate_bridge, established_rows)
from .interface import (Request, INDEPENDENT, JOINT, ROUTES, checked_json, digest,
                        download, encode, ranked, write_new)
from .runtime import installation


def example(response=True):
    return Request(INDEPENDENT, "established", "balanced", response, ("a", "b"),
                   ("CCO", "CCN"), digest(b"example"))


def result(req):
    return [dict(query_id=k, applied="balanced", identity_alert=(k == "b"), evidence={},
                 targets=[dict(accession=f"Q{i:05d}", rank=i, evidence={}) for i in range(1, 11)])
            for k in req.ids]


def query():
    return dict(mode=INDEPENDENT, coverage="reviewed", objective="balanced", response=False,
                queries=[dict(query_id="a", smiles="CCO"), dict(query_id="b", smiles="CCN")])


class Scorer:
    def annotate(self, smiles, targets):
        return [[None] + [float(10 - k) for k in range(9)] for _ in smiles]


class Contract(unittest.TestCase):
    def test_strict_json(self):
        for raw in (b'{"a":1,"a":2}', b'{"a":{"b":1,"b":2}}', b'[]', b'{"a":NaN}'):
            with self.assertRaises(ValueError):
                checked_json(raw)

    def test_server_parameters_never_accepted(self):
        for extra in ({"paths": {}}, {"threads": 999}, {"mode": "shortcut"},
                      {"coverage": "other"}, {"response": 1}, {"objective": "magic"},
                      {"coverage": "established", "objective": "selective"}):
            with self.assertRaises(ValueError):
                Request.parse({**query(), **extra})

    def test_identifiers(self):
        for unsafe in ("../raw", "=1+1", "dup\ta", "A" * 65, "", "b"):
            x = query()
            x["queries"][0]["query_id"] = unsafe
            with self.assertRaises(ValueError):
                Request.parse(x)

    def test_missing_or_too_many_queries(self):
        q = query()["queries"]
        for x in (dict(queries=[]), dict(mode=JOINT, queries=q[:1]),
                  dict(coverage="established", queries=q * 81)):
            with self.assertRaises(ValueError):
                Request.parse({**query(), **x})

    def test_separate_scores(self):
        req = example()
        rows = result(req)
        a = ranked(req, rows, {}, Scorer())
        b = ranked(replace(req, response=False), rows, {})
        for x, y in zip(a["results"], b["results"]):
            self.assertEqual([t["accession"] for t in x["targets"]],
                             [t["accession"] for t in y["targets"]])
            self.assertTrue(all(t["response_status"] == "not_requested" for t in y["targets"]))
        self.assertEqual(a["results"][0]["targets"][0]["response_status"], "outside_response_axis")
        self.assertTrue(all(t["response_margin"] is None and t["response_status"] == "overlap_guard"
                            for t in a["results"][1]["targets"]))
        self.assertNotIn("response_margin", rows[0]["targets"][0])
        self.assertEqual(len(download(a).splitlines()), 21)
        with self.assertRaises(ValueError):
            ranked(req, rows, {})

    def test_reject_invalid_rank(self):
        req = example(False)
        for change in (dict(rank=7), dict(accession="Q00002"), dict(accession="=bad")):
            rows = result(req)
            rows[0]["targets"][0].update(change)
            with self.assertRaises(ValueError):
                ranked(req, rows, {})
        with self.assertRaises(ValueError):
            ranked(req, result(req)[::-1], {})

    def test_freeze_identity_alert(self):
        req = example(False)
        rows = result(req)
        del rows[0]["identity_alert"]
        with self.assertRaises(ValueError):
            ranked(req, rows, {})
        with self.assertRaises(ValueError):
            established_rows(replace(req, coverage="reviewed"), [], "a")

    def test_no_bad_response(self):
        class Broken:
            def annotate(self, smiles, targets):
                return [[float("inf")] * 10 for _ in smiles]

        req = example()
        with self.assertRaises(ValueError):
            ranked(req, result(req), {}, Broken())
        with self.assertRaises(ValueError):
            response_model(None, None)

    def test_atomic_receipt(self):
        req = example(False)
        payload = ranked(req, result(req), {})
        with tempfile.TemporaryDirectory() as folder:
            f = Path(folder) / "new"
            rec = deliver(f, payload)
            self.assertEqual(rec, checked_json((f / "complete.json").read_bytes()))
            for name, expected in rec["files"].items():
                self.assertEqual(digest((f / name).read_bytes()), expected)
            with self.assertRaises(FileExistsError):
                deliver(f, payload)

    def test_private_code_hashes(self):
        with installation() as root:
            self.assertEqual(reviewed.sha(root / "serve20.py"), CPU)
            self.assertEqual(reviewed.sha(root / "canonical20.py"), MOLECULAR)
            self.assertEqual(reviewed.sha(root / "contract20.py"), CONTRACT)
            self.assertEqual(3, len(list((root.parent / "independent").glob("raw_*.py"))))
        self.assertFalse(root.exists())

    def test_singleton_installation(self):
        from .backends import encoder, STRICT_WORKER, SINGLETON

        self.assertEqual(encoder("batch"), ("canonical20.py", MOLECULAR, []))
        self.assertEqual(encoder("singleton"), ("resolved20.py", SINGLETON, ["1"]))
        with self.assertRaises(ValueError):
            encoder("automatic")
        with installation() as root:
            self.assertEqual(reviewed.sha(root / "resolved20.py"), SINGLETON)
            self.assertEqual(reviewed.sha(root / "deterministic20.py"), STRICT_WORKER)
            self.assertTrue((root / "tanimoto20.py").is_file())
            self.assertTrue((root / "source_kernels20.py").is_file())

    def test_projected_worker_layout(self):
        import ast
        from .__main__ import parser
        from .backends import encoder, PROJECTED, PROJECTED_SUPPORT, PROJECTED_TILES, STRICT_WORKER

        self.assertEqual(encoder("projected"), encoder("singleton"))
        cli = parser()
        args = cli.parse_args(["predict", "request", "output", "--molecular-engine", "projected"])
        self.assertEqual(args.molecular_engine, "projected")
        with installation() as root:
            f = root / "projected_service20.py"
            self.assertEqual(reviewed.sha(f), PROJECTED)
            # Check the self-pinned imports without importing the private research stack.
            pins = {item.targets[0].id: ast.literal_eval(item.value)
                    for item in ast.parse(f.read_text(encoding="utf8")).body
                    if isinstance(item, ast.Assign) and isinstance(item.targets[0], ast.Name)
                    and item.targets[0].id == "PINS"}["PINS"]
            self.assertEqual(pins, {"deterministic20": STRICT_WORKER, "panel_tiles20": PROJECTED_TILES,
                                    "panel_support20": PROJECTED_SUPPORT})
            for name, expected in pins.items():
                self.assertEqual(reviewed.sha(root / (name + ".py")), expected)

    def test_population_worker_layout(self):
        from .__main__ import parser
        from .backends import encoder
        from .runtime import acquisition, population, ACQUISITION_ENGINES, POPULATION_ENGINES

        release = population()
        self.assertEqual(release["algorithm"], "proposal-populations-singleton-v1")
        self.assertEqual(set(release["native"]) & set(release["independent"]), set())
        self.assertEqual(18, len(release["native"]))
        self.assertEqual(3, len(release["independent"]))
        self.assertEqual(encoder("population"), encoder("population-projected"))
        self.assertNotEqual(encoder("singleton"), encoder("population"))
        for engine in POPULATION_ENGINES:
            cli = parser()
            args = cli.parse_args(["predict", "request", "output", "--molecular-engine", engine])
            self.assertEqual(args.molecular_engine, engine)
            with installation(engine) as root:
                for kind in ("native", "independent"):
                    folder = root.parent / kind
                    records = release[kind].copy()
                    if kind == "native" and engine in ACQUISITION_ENGINES:
                        records.update(acquisition(engine)[kind])
                    self.assertEqual({p.name for p in folder.iterdir()}, set(records))
                    for name, record in records.items():
                        file = folder / name
                        self.assertEqual(reviewed.sha(file), record["sha256"])
                        self.assertEqual(file.stat().st_size, record["bytes"])
                        if file.suffix == ".py":
                            compile(file.read_bytes(), file.name, "exec")
                        else:
                            import shutil
                            import subprocess
                            allowed = {"capture_bits20.cpp", "capture_ordinal20.cpp"}
                            if engine == "acquisition-resident":
                                allowed.add("packed_intersection20.cpp")
                            self.assertIn(name, allowed)
                            if shutil.which("g++"):
                                subprocess.run(["g++", "-std=c++17", "-fopenmp", "-fsyntax-only", str(file)],
                                               check=True, timeout=45)
                self.assertEqual(encoder(engine)[1], reviewed.sha(root / "population_encode20.py"))
                self.assertFalse((root / "held20.py").exists())
            self.assertFalse(root.exists())

    def test_acquisition_service_chain(self):
        from .runtime import ISOLATED, TILED, acquisition

        with self.assertRaises(ValueError):
            acquisition("unregistered")
        self.assertEqual(acquisition(ISOLATED)["session"], "acquisition_fields20.Session")
        self.assertEqual(acquisition()["session"], "acquisition_live20.Session")
        self.assertEqual(acquisition(TILED)["session"], "acquisition_tile20.Session")
        with installation(TILED) as home:
            for caller, callee, field in (
                ("acquisition_tile20", "acquisition_fields20", "PREVIOUS"),
                ("acquisition_tile20", "capture_search20", "REFERENCE"),
                ("acquisition_fields20", "acquisition_reader20", "SOURCE"),
                ("acquisition_reader20", "acquisition_live20", "SOURCE"),
                ("acquisition_reader20", "witness_partition20", "READER"),
            ):
                source = (home / (caller + ".py")).read_text(encoding="utf8")
                expected = reviewed.sha(home / (callee + ".py"))
                self.assertIn(field + "='" + expected + "'", source)

    def test_resident_implementation(self):
        from .runtime import RESIDENT, acquisition
        self.assertEqual(acquisition(RESIDENT)["session"], "acquisition_fast20.Session")
        with installation(RESIDENT) as root:
            for source, bindings in (
                ("acquisition_fast20.py", ("acquisition_tile20.py", "fixed_views20.py", "packed_service20.py")),
                ("packed_service20.py", ("packed_intersection20.cpp", "panel_support20.py")),
            ):
                caller = (root / source).read_text(encoding="utf8")
                for name in bindings:
                    self.assertIn(reviewed.sha(root / name), caller)

    def test_population_worker_rejects_altered_code(self):
        from .runtime import _release_bytes, installation, population

        with installation() as original:
            code = original / "deterministic20.py"
            with self.assertRaisesRegex(ValueError, "Released bytes"):
                _release_bytes(code, code.read_bytes() + b"# different source\n", {}, population())
        with self.assertRaises(ValueError):
            with installation("unpublished"):
                self.fail("Unknown method activated")

    def test_molecular_worker_settings(self):
        from .__main__ import parser
        from .backends import encode_established
        from unittest.mock import patch

        cli = parser()
        job = cli.parse_args(["encode", "x", "y", "--molecular-config", "model",
                              "--molecular-engine", "singleton"])
        self.assertEqual(job.molecular_engine, "singleton")
        with installation() as root, tempfile.TemporaryDirectory() as fd:
            base = Path(fd)
            packet = base / "prefix"
            expected = digest(b"{}")

            def invocation(cmd, check):
                self.assertTrue(check)
                self.assertEqual(cmd[2], str(root / "resolved20.py"))
                self.assertEqual(cmd[-2:], ["1", "--launch"])
                self.assertEqual(Path(cmd[-4]).read_bytes(), example().molecules())
                packet.mkdir()
                write_new(packet / "receipt.json", b"{}")

            with patch("subprocess.run", side_effect=invocation):
                actual = encode_established(example(), base / "config", packet,
                                            runtime=root, engine="singleton")
                self.assertEqual(actual, expected)
            with self.assertRaises(ValueError):
                encode_established(replace(example(), coverage="reviewed"),
                                   base / "config", packet, runtime=root, engine="singleton")

    def test_adaptive_route_and_reporting(self):
        from types import SimpleNamespace
        from .extensions import allowed, describe_library
        joint = replace(example(), mode=JOINT)
        allowed(joint, "adaptive")
        for other in (example(), replace(joint, coverage="reviewed")):
            with self.assertRaises(ValueError):
                allowed(other, "adaptive")
        guard = SimpleNamespace(eligible=[True, True, False], active=[True, False, False])
        rows = [dict(identity_alert=alert, applied="adaptive_vote", evidence={})
                for alert in (False, False, True)]
        describe_library(rows, guard)
        self.assertEqual([r["applied"] for r in rows],
                         ["adaptive_vote", "registered_dominance", "primary_guard"])
        self.assertEqual([r["evidence"]["library_used"] for r in rows], [True, False, False])
        rows[2]["identity_alert"] = False
        with self.assertRaises(ValueError):
            describe_library(rows, guard)

    def test_experimental_ranking_scope(self):
        from .extensions import allowed
        req = replace(example(), objective="recovery")
        self.assertEqual(req.route, "recovery")
        allowed(req, "agreement")
        allowed(req, "reporting")
        for other in [example(), replace(req, coverage="reviewed"),
                      replace(example(), mode=JOINT)]:
            with self.assertRaises(ValueError):
                allowed(other, "agreement")
            with self.assertRaises(ValueError):
                allowed(other, "reporting")
        with self.assertRaises(ValueError):
            allowed(req, "unregistered")

    @unittest.skipUnless(find_spec("numpy"), "Requires numerical worker")
    def test_protected_placement(self):
        import numpy as np
        from .extensions import assert_order
        block = np.array([True, False])
        eligible = np.arange(16)
        prev = np.vstack([np.arange(10), np.arange(10)])
        lead = prev.copy()
        lead[1, :2] = [1, 0]
        out = lead.copy()
        out[1, 9] = 11
        assert_order(prev, eligible, block, lead, out, ~block)
        for bad in [prev, lead[:, ::-1], out * 0]:
            with self.assertRaises(ValueError):
                assert_order(prev, eligible, block, lead, bad, ~block)
        with self.assertRaises(ValueError):
            assert_order(prev, eligible, block, lead, out, np.array([True, True]))

    def test_bridge_bindings(self):
        req = example()
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            f = base / "frozen"
            f.mkdir()
            write_new(f / "input.npz", b"test")
            payload = digest(b"test")
            proof = dict(mode="frozen", fold=None, packet=dict(file=payload), count=2)
            write_new(f / "request.json", encode(proof))
            info = dict(algorithm="canonical-160-high-v1", source={"canonical20": MOLECULAR,
                        "contract20": CONTRACT}, branch_width=160, policy="high")
            key = dict(source=digest(req.molecules()), held_role=None, paired=False, resources=info)
            role = dict(request=digest(encode(proof)), payload=payload, count=2)
            rec = dict(key=key, roles=dict(frozen=role), molecules=2)
            p = base / "receipt.json"
            write_new(p, encode(rec))
            self.assertEqual(validate_bridge(req, base, digest(encode(rec))), f)
            for bad, seal in ((req, "0" * 64), (replace(req, smiles=req.smiles[::-1]), digest(encode(rec)))):
                with self.assertRaises(ValueError):
                    validate_bridge(bad, base, seal)
            rec["key"]["held_role"] = 0
            p.write_bytes(encode(rec))
            with self.assertRaises(ValueError):
                validate_bridge(req, base, digest(encode(rec)))

    def test_reviewed_joint_prefix(self):
        req = replace(example(False), mode=JOINT, coverage="reviewed")
        order = [t["accession"] for t in result(req)[0]["targets"]]
        rows = [dict(query_id=i, applied="tail", eligible=True, peer_eligible=True,
                     response_eligible=True, refresh_eligible=True, order=order, independent_order=order,
                     ranked=[dict(rank=j + 1, uniprot=p, reviewed_index=j) for j, p in enumerate(order)])
                for i in req.ids]
        packet = dict(results=rows, mode=JOINT, strategy="tail", rows=2, catalogue=20429,
                      through=2024, development=True, architecture="1.0", graph=PEER_GRAPH,
                      input_sha256=digest(req.tsv()), source=reviewed.PROGRAM,
                      release=reviewed.RELEASE, **REVIEWED_BUNDLES)
        ranked(req, *reviewed_rows(req, packet))
        for change in (dict(input_sha256="invalid"), dict(catalogue=2117), dict(strategy="recovery")):
            with self.assertRaises(ValueError):
                reviewed_rows(req, {**packet, **change})
        packet["results"][0]["independent_order"] = order[::-1]
        with self.assertRaises(ValueError):
            reviewed_rows(req, packet)


@unittest.skipUnless(find_spec("rdkit"), "chemistry extra is required")
class Inputs(unittest.TestCase):
    def test_supported_routes(self):
        for (axis, mode, objective), route in ROUTES.items():
            req = Request.parse({**query(), "coverage": axis, "mode": mode, "objective": objective})
            self.assertEqual(req.route, route)

    def test_equivalent_spelling(self):
        x = query()
        x["queries"][1]["smiles"] = "OCC"
        self.assertEqual(Request.parse(x).molecules(), b"CCO\nCCO\n")
        with self.assertRaises(ValueError):
            Request.parse({**x, "mode": JOINT})

    def test_unexpected_parent(self):
        for bad in ("CCO.C", "*", "CC(O", "CCN caption", "[CH3:5]C", "C\nC", "[Na+].[Cl-]"):
            x = query()
            x["queries"][0]["smiles"] = bad
            with self.assertRaises(ValueError):
                Request.parse(x)

    def test_stereochemistry(self):
        x = copy.deepcopy(query())
        for row, s in zip(x["queries"], ("F[C@H](Cl)Br", "F[C@@H](Cl)Br")):
            row["smiles"] = s
        req = Request.parse(x)
        self.assertNotEqual(*req.smiles)


if __name__ == "__main__":
    unittest.main()
