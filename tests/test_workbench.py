"""Loopback GUI integration and compatibility with explicit resource choices."""

import csv
import io
import os
import time
import unittest
from importlib.util import find_spec
from unittest.mock import patch

from aigis.predictor import TargetPredictor


class Selection(unittest.TestCase):
    def test_no_resources_never_selects_an_example(self):
        with (
            patch.dict(os.environ, {}, clear=True),
            self.assertRaisesRegex(ValueError, "model directory"),
        ):
            TargetPredictor()

    def test_explicit_choice_overrides_environment(self):
        with (
            patch.dict(os.environ, {"AIGIS_TRANSFER_DIR": "ignore"}),
            patch("aigis.predictor.CompactPredictor") as compact,
        ):
            client = TargetPredictor(compact_dir="one")
            self.assertEqual(client.tasks, ("general",))
            client.predict("CC")
            compact.return_value.predict.assert_called_once_with("CC", top_k=10)
            with self.assertRaisesRegex(ValueError, "installed task"):
                client.predict("CC", task="inhibition")

    def test_endpoints_share_one_loaded_model(self):
        with patch("aigis.predictor.TransferPredictor") as transfer:
            client = TargetPredictor(transfer_dir="two")
            self.assertEqual(client.tasks, ("affinity", "inhibition"))
            client.predict("CC", task="affinity", top_k=5)
            client.predict_many(["CC", "CCC"], task="inhibition", top_k=7)
            transfer.assert_called_once_with("two")
            transfer.return_value.predict.assert_called_once_with(
                "CC", endpoint="affinity", top_k=5
            )
            transfer.return_value.predict_many.assert_called_once_with(
                ["CC", "CCC"], endpoint="inhibition", top_k=7
            )


@unittest.skipUnless(find_spec("flask"), "requires gui extra")
class BrowserContract(unittest.TestCase):
    def app(self, **options):
        from aigis.gui.web import create_app

        app = create_app(**options)
        state = app.extensions["aigis_gui"]
        self.addCleanup(state["executor"].shutdown)
        client = app.test_client()
        for _ in range(800):
            status = client.get("/api/status").get_json()
            if status["ready"] or status["error"]:
                return client, status
            time.sleep(0.05)
        self.fail("model loading timed out")

    def result(self, client, spec):
        reply = client.post("/api/jobs", json=spec)
        self.assertEqual(reply.status_code, 202, reply.get_json())
        job = reply.get_json()["job"]
        for _ in range(500):
            state = client.get("/api/jobs/" + job).get_json()
            if state["status"] == "complete":
                return state["result"], job
            self.assertNotEqual(state["status"], "failed", state)
            time.sleep(0.02)
        self.fail("request did not complete")

    def test_no_silent_fallback(self):
        from aigis.gui.web import create_app

        with self.assertRaises(ValueError):
            create_app(demo=True, compact="impossible")
        with self.assertLogs("aigis.gui.web", level="ERROR"):
            client, state = self.app(transfer="missing-test-directory")
        self.assertFalse(state["ready"])
        self.assertEqual(state["models"], [])
        self.assertIn(b"workbench.js", client.get("/").data)
        self.assertEqual(
            client.post("/api/jobs", json={"smiles": "CC"}).status_code, 503
        )
        self.assertEqual(
            client.post("/api/jobs", json={"smiles": "CC", "top_k": 2638}).status_code,
            400,
        )
        self.assertEqual(
            client.post(
                "/api/jobs", json={"kind": "network", "smiles": "CC"}
            ).status_code,
            400,
        )

    def test_browser_csv_keeps_errors_and_evidence(self):
        from aigis.gui.web import workbench_csv

        fixture = {
            "model": "inhibition",
            "bundle": "fixture",
            "results": [
                {
                    "rank": 1,
                    "score": -1.2,
                    "evidence": {"inhibition": {"weak": {"ligands": 3}}},
                    "strongest_link": {"relation": "sequence"},
                }
            ],
        }
        rows = list(
            csv.DictReader(
                io.StringIO(
                    workbench_csv(
                        [
                            {"id": "=1+1", "prediction": fixture},
                            {"id": "bad", "error": "Invalid"},
                        ],
                        "batch",
                    )
                )
            )
        )
        self.assertEqual(rows[0]["id"], "'=1+1")
        self.assertEqual(rows[0]["score"], "-1.2")
        self.assertEqual(rows[0]["inhibition_weak_ligands"], "3")
        self.assertEqual(rows[0]["link_relation"], "sequence")
        self.assertEqual(rows[1]["error"], "Invalid")

    @unittest.skipUnless(
        os.environ.get("AIGIS_TEST_TRANSFER_DIR")
        and os.environ.get("AIGIS_TEST_MODEL_DIR"),
        "requires both local models",
    )
    def test_real_local_modes_and_downloads(self):
        client, state = self.app(
            compact=os.environ["AIGIS_TEST_MODEL_DIR"],
            transfer=os.environ["AIGIS_TEST_TRANSFER_DIR"],
        )
        self.assertTrue(state["ready"], state)
        self.assertEqual(
            [m["id"] for m in state["models"]], ["general", "affinity", "inhibition"]
        )
        self.assertEqual(
            client.post(
                "/api/jobs", json={"model": "unconfigured", "smiles": "CC"}
            ).status_code,
            422,
        )
        for key in ("general", "affinity", "inhibition"):
            data, job = self.result(
                client, {"model": key, "top_k": 3, "smiles": "CC(=O)Oc1ccccc1C(=O)O"}
            )
            self.assertFalse(data["synthetic"])
            self.assertEqual(data["model"], key)
            self.assertEqual(len(data["results"]), 3)
            self.assertEqual(
                client.get("/api/export/" + job + "/json").get_json(), data
            )
            csv_data = client.get("/api/export/" + job + "/csv").get_data(as_text=True)
            rows = list(csv.DictReader(io.StringIO(csv_data)))
            self.assertEqual(
                [r["accession"] for r in rows],
                [r["accession"] for r in data["results"]],
            )
            if key == "general":
                self.assertIn("affinity_positive_count", rows[0])
            else:
                self.assertIn("inhibition_weak_ligands", rows[0])
