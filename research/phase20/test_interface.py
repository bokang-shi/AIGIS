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
