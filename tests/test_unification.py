"""The shared request, calibrated panel and learned orders are subject to the same release rules."""
import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

import numpy as np

from aigis.release import contracts
from aigis.release.admission import Admission, integrate, model_input
from aigis.release.staging import Jobs, MAX_JOBS
from research.phase20.interface import digest, encode


class UnifiedTests(unittest.TestCase):
    def setUp(self):
        self.payload = dict(coverage="established", mode="Independent Prediction", objective="balanced",
                            response=False, queries=[dict(query_id="b", smiles="OCC"),
                                                     dict(query_id="a", smiles="CCC")])
        self.req = contracts.parse(self.payload)
        self.names = {n: "P%05d" % n for n in range(11, 24)}
        self.panel = np.array([list(range(11, 21)), list(range(13, 23))])
        self.order = [self.names[x] for x in range(23, 13, -1)]
        self.packet = dict(basis="learned", canonical=digest(self.req.tsv()), mode=self.req.mode,
                           orders={"a": self.order})

    def test_coverage_matrix_and_no_model_override(self):
        seen = []
        for axis in ["established", "reviewed"]:
            for mode in ["Independent Prediction", "Joint Prediction"]:
                for objective in ["balanced", "selective"]:
                    for response in [False, True]:
                        data = dict(self.payload, mode=mode, coverage=axis, objective=objective, response=response)
                        if (axis, mode, objective) == ("reviewed", "Joint Prediction", "selective"):
                            with self.assertRaises(ValueError):
                                contracts.parse(data)
                            continue
                        seen.append(contracts.parse(data).tsv())
        self.assertEqual(len(seen), 14)
        self.assertEqual(len(set(seen)), 1)
        with self.assertRaises(ValueError):
            contracts.parse(dict(self.payload, engine="other"))

    def test_named_candidates_and_withheld_rows(self):
        new, trace = integrate(self.req, [1, 0], self.names, self.panel, self.packet)
        self.assertEqual(new[0].tolist(), list(range(23, 13, -1)))
        self.assertEqual(new[1].tolist(), self.panel[1].tolist())
        self.assertEqual(trace[0], {"admission": "learned", "native_agreement": 7})
        self.assertEqual(trace[1]["admission"], "row_eligibility")
        self.assertEqual(self.panel[0, 0], 11)

    def test_library_membership_and_stale_request(self):
        req = replace(self.req, mode="Joint Prediction")
        names = dict(self.packet, mode=req.mode)
        new, evidence = integrate(req, [0, 1], self.names, self.panel, names)
        np.testing.assert_array_equal(new, self.panel)
        self.assertEqual({r["admission"] for r in evidence}, {"library_eligibility"})
        for bad in (self.packet, dict(names, canonical="stale"), dict(names, basis="memory_budget")):
            with self.assertRaises(ValueError):
                integrate(req, [0, 1], self.names, self.panel, bad)

    def test_invalid_candidates_are_never_admitted(self):
        for names in (self.order[:9], ["P00017"] * 10, ["P99999"] + self.order[1:]):
            with self.assertRaises(ValueError):
                integrate(self.req, [0, 1], self.names, self.panel, dict(self.packet, orders={"a": names}))

    def test_only_objective_and_response_reuse_admission(self):
        model = Mock()
        with patch("aigis.release.admission.startup_budget", return_value=True), \
                patch("aigis.release.admission.extract", return_value=self.packet):
            admission = Admission(model)
            for obj in ["balanced", "selective"]:
                raw = dict(self.payload, objective=obj, response=obj == "selective")
                self.assertEqual(admission(raw, contracts.parse(raw)), self.packet)
            model.propose.assert_called_once()
            payload, request = model.propose.call_args.args
            self.assertEqual(payload, model_input(self.payload))
            self.assertEqual(request.raw_sha256, digest(encode(payload)))
            changed = dict(self.payload, mode="Joint Prediction")
            admission(changed, contracts.parse(changed))
            self.assertEqual(model.propose.call_count, 2)
            admission.ready = False
            self.assertEqual(admission(self.payload, self.req), {"basis": "memory_budget"})

    def test_independent_overlap_is_local(self):
        from pathlib import Path
        model = Mock(root=Path("."))
        model.propose.side_effect = [None, object()]
        with patch("aigis.release.admission.startup_budget", return_value=True), \
                patch("aigis.release.local_specialist.overlap", return_value=[1]), \
                patch("aigis.release.admission.extract", return_value=self.packet.copy()):
            result = Admission(model)(self.payload, self.req)
            payload, sub = model.propose.call_args.args
            self.assertEqual(sub.ids, ("a",))
            self.assertEqual(sub.raw_sha256, digest(encode(payload)))
            self.assertEqual(result["canonical"], digest(self.req.tsv()))

    def test_finished_downloads_do_not_block_full_matrix(self):
        jobs = Jobs(Mock())
        self.addCleanup(jobs.close)
        def complete(job, *_):
            import time
            job.ended = time.monotonic()
            job.files = {"targets.tsv": b"data"}
        with patch.object(jobs, "_run", side_effect=complete):
            for _ in range(MAX_JOBS):
                key = jobs.submit(self.payload, self.req)
                self.assertIsNotNone(key)
                jobs.pool.submit(lambda: None).result(timeout=5)
            self.assertGreaterEqual(MAX_JOBS, 14)
            self.assertIsNone(jobs.submit(self.payload, self.req))
            self.assertEqual(jobs.get(key, "targets.tsv"), b"data")
