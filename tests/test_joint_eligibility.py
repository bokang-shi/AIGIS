"""Integrated Joint admission must count cleared chemical owners, not submitted rows."""
from dataclasses import replace
from types import SimpleNamespace
import unittest

import numpy as np

from aigis.release import contracts
from aigis.release._specialist_cpu import _eligible_graph
from aigis.release.admission import extract, integrate
from aigis.release.provider import admission_method, historical_result, method


class JointEligibilityTests(unittest.TestCase):
    def setUp(self):
        self.request = contracts.parse(dict(
            mode="Joint Prediction", coverage="established", objective="balanced", response=False,
            queries=[dict(query_id="one", smiles="CCC"), dict(query_id="two", smiles="CCO")]))
        self.axis = {i: f"P{i:05d}" for i in range(12)}
        self.names = list(self.axis.values())[:10]
        self.native = np.array([range(2, 12)])
        self.reply = dict(
            schema="aigis-h-provider-v1", method="independent", request_sha256=self.request.raw_sha256,
            proof_sha256="1" * 64,
            results=[dict(query_id="one", status="eligible", parent=self.names, targets=self.names),
                     dict(query_id="two", status="overlap_guard", parent=[], targets=[])])

    def test_policy_uses_approved_owners_and_preserves_archived_request(self):
        req = replace(self.request, ids=tuple(map(str, range(29))), smiles=tuple("C" * (i + 1) for i in range(29)))
        self.assertEqual(method(req), "community")
        self.assertEqual(admission_method(req, None), "community")
        for voters, expected in ((1, "independent"), (2, "joint"), (22, "joint"), (23, "atom22"),
                                 (28, "atom22"), (29, "community")):
            self.assertEqual(admission_method(req, voters), expected)
        for invalid in (True, 3.0, -1, 30):
            with self.assertRaises(ValueError):
                admission_method(req, invalid)
        with self.assertRaises(ValueError):
            admission_method(replace(req, mode="Independent Prediction"), 1)
        with self.assertRaises(ValueError):
            historical_result(self.request, self.reply)

    def test_single_voter_fallback_preserves_identity_and_attests_actual_policy(self):
        historical = historical_result(self.request, self.reply, voters=1)
        historical.update(response=False, submitted=2)
        packet = extract(historical, self.request)
        self.assertEqual(packet["mode"], "Joint Prediction")
        self.assertEqual(packet["policy"], "independent")
        self.assertEqual(packet["approved_voters"], 1)
        self.assertEqual(list(packet["orders"]), ["one"])
        ranks, evidence = integrate(self.request, [0], self.axis, self.native, packet, voters=1)
        np.testing.assert_array_equal(ranks[0], np.arange(10))
        self.assertEqual(evidence[0]["admission"], "learned")
        for voters in (None, 2):
            fallback, trace = integrate(self.request, [0], self.axis, self.native, packet, voters=voters)
            np.testing.assert_array_equal(fallback, self.native)
            self.assertEqual(trace[0]["admission"], "library_eligibility")
        with self.assertRaises(ValueError):
            historical_result(self.request, self.reply, voters=2)

    def test_identity_clearance_precedes_peer_depth_choice(self):
        calls = []

        def graph(smiles, fp, enabled, threads, scheme):
            calls.append(scheme)
            return SimpleNamespace(enabled=enabled, representatives=np.flatnonzero(enabled))

        run = _eligible_graph(graph)
        enabled = np.arange(29) < 22
        run(None, None, enabled, 1, "atom22")
        self.assertEqual(calls, ["ordinary"])
        calls.clear()
        enabled[22] = True
        run(None, None, enabled, 1, "atom22")
        self.assertEqual(calls, ["ordinary", "atom22"])
        calls.clear()
        run(None, None, enabled, 1, "ordinary")
        self.assertEqual(calls, ["ordinary"])

    def test_peer_policy_cannot_change_owners(self):
        def graph(smiles, fp, enabled, threads, scheme):
            owners = np.arange(23) if scheme == "ordinary" else np.arange(1, 24)
            return SimpleNamespace(enabled=enabled, representatives=owners)

        with self.assertRaises(ValueError):
            _eligible_graph(graph)(None, None, np.ones(24, bool), 1, "atom22")
