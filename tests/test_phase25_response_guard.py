"""Synthetic response overlap. No fitted weights or private data are needed."""
import copy
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from aigis.release import contracts, response_guard as guard
from research.phase19.response import chemistry
from research.phase20.interface import digest, ranked


def _entry(smiles, accession):
    return sha256(chemistry.encode([smiles])).digest() + accession.encode("ascii").ljust(10, b"\0")


class _Scores:
    def annotate(self, smiles, targets):
        return [[float(i) if i < 9 else None for i in range(10)] for _ in smiles]


class ResponseGuardTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "index.bin"
        self.raw = b"".join(sorted((_entry("CCC", "P00003"), _entry("CCC", "P00004"),
                                   _entry("CCO", "P00222"), _entry("C[C@@H](F)Cl", "P11111"))))
        self.path.write_bytes(self.raw)
        for mock in (patch.dict(os.environ, AIGIS_RESPONSE_GUARD=str(self.path)),
                     patch.object(guard, "INDEX_BYTES", len(self.raw)),
                     patch.object(guard, "INDEX_SHA256", sha256(self.raw).hexdigest())):
            mock.start()
            self.addCleanup(mock.stop)

    def packet(self, established=False, response=True):
        queries = [dict(query_id=k, smiles=s) for k, s in
                   (("unavailable", "CCC"), ("novel", "CCN"), ("pair", "CCC"), ("related", "OCC"))]
        req = contracts.parse(dict(mode="Independent Prediction", objective="balanced",
                                   coverage="established" if established else "reviewed",
                                   response=response, queries=queries))
        issued = replace(req, ids=req.ids[1:], smiles=req.smiles[1:]) if established else req
        targets = [dict(rank=i + 1, accession=f"P{i:05d}", evidence={}) for i in range(10)]
        rows = [dict(query_id=k, identity_alert=k == "unavailable", applied="test", evidence={},
                     targets=targets) for k in issued.ids]
        result = ranked(issued, rows, {}, _Scores())
        if established:
            result.update(canonical_input_sha256=digest(req.tsv()), issued_input_sha256=digest(issued.tsv()),
                          status=[dict(query_id=k, state="issued" if k in issued.ids else "overlap_guard")
                                  for k in req.ids])
            for row in result["results"]:
                for target in row["targets"]:
                    target.update(retrieval_score=.1, molecular_score=.2, ranking_score=.3, selection_score=None)
        return result, req

    def test_both_axes_skip_blocked_rows_and_preserve_rank_and_unseen_margins(self):
        for established in (False, True):
            with self.subTest(established=established):
                packet, req = self.packet(established)
                before = copy.deepcopy(packet["results"])
                out = self.path.parent / req.coverage
                contracts.deliver(packet, req, out)
                contracts.verify(out, req)
                actual = json.loads((out / "predictions.json").read_bytes())
                self.assertEqual(actual["provenance"][guard.GUARD], guard.INDEX_SHA256)
                for row, prior in zip(actual["results"], before, strict=True):
                    q = row["query_id"]
                    self.assertEqual(guard.INPUT in row["evidence"], q in ("pair", "related"))
                    for target, old in zip(row["targets"], prior["targets"], strict=True):
                        if not established:
                            old.update(dict.fromkeys(contracts.SCORES))
                        if q == "pair" and old["rank"] in (4, 5):
                            old.update(response_margin=None, response_status="training_pair")
                            old["evidence"][guard.PAIR] = True
                        self.assertEqual(target, old)

    def test_model_input_equality_includes_the_model_stereo_policy(self):
        self.assertEqual(list(guard._matches(self.raw, ["C[C@H](F)Cl", "C[C@@H](F)Cl", "CCN"])),
                         [{"P11111"}, {"P11111"}, set()])

    def test_no_guard_has_identical_behavior_and_no_response_never_reads_an_index(self):
        packet, req = self.packet(response=False)
        self.path.unlink()
        contracts.deliver(packet, req, self.path.parent / "no_response")
        self.assertNotIn(guard.GUARD, packet["provenance"])
        os.environ.pop("AIGIS_RESPONSE_GUARD")
        packet, req = self.packet()
        contracts.deliver(packet, req, self.path.parent / "legacy")
        self.assertNotIn(guard.GUARD, packet["provenance"])
        self.assertEqual(packet["results"][2]["targets"][3]["response_margin"], 3.)

    def test_invalid_index_blocks_publication_and_never_accepts_request_paths(self):
        packet, req = self.packet()
        destination = self.path.parent / "invalid"
        self.path.write_bytes(b"!" * len(self.raw))
        with self.assertRaisesRegex(ValueError, "index changed"):
            contracts.deliver(packet, req, destination)
        self.assertFalse(destination.exists())
        with self.assertRaises(ValueError):
            guard._read("relative.bin")
        with self.assertRaises(ValueError):
            contracts.parse(dict(coverage="reviewed", mode="Independent Prediction", objective="balanced",
                                 response=True, queries=[dict(query_id="q", smiles="CCC")],
                                 response_guard=str(self.path)))

    def test_inconsistent_training_annotations_fail_validation(self):
        packet, req = self.packet()
        contracts.deliver(packet, req, self.path.parent / "valid")
        profile = contracts._profile(req)
        for bad in ("unmarked", "forged", "missing_input", "score", "old_alert", "false"):
            with self.subTest(bad=bad):
                result = copy.deepcopy(packet)
                row = result["results"][2]
                t = row["targets"][3]
                if bad == "unmarked":
                    del t["evidence"][guard.PAIR]
                elif bad == "forged":
                    result["provenance"][guard.GUARD] = "0" * 64
                elif bad == "missing_input":
                    del row["evidence"][guard.INPUT]
                elif bad == "score":
                    t["response_margin"] = 3.
                elif bad == "old_alert":
                    result["results"][0]["evidence"][guard.INPUT] = True
                else:
                    t["evidence"][guard.PAIR] = False
                with self.assertRaises(ValueError):
                    contracts._validate(result, profile)
        with self.assertRaises(ValueError):
            contracts.deliver(packet, req, self.path.parent / "twice")
