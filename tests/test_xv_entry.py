"""Research entry point, policy and manifest contract without private data."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

from aigis.phase15 import __main__ as cli, resources
from aigis.phase15.predictor import Predictor, stable_ten


class ResearchContract(unittest.TestCase):
    def test_different_admission_and_priority(self):
        q = np.repeat(np.arange(2), 12)
        t = np.tile(np.arange(12), 2)
        a = -t.astype(float)
        ids, entry, priority = stable_ten(q, t, a, -a)
        np.testing.assert_array_equal(ids, np.tile(np.arange(9, -1, -1), (2, 1)))
        np.testing.assert_array_equal(entry, -priority)
        tie = stable_ten(q, t, np.zeros_like(a), np.zeros_like(a))[0]
        np.testing.assert_array_equal(tie, np.tile(np.arange(10), (2, 1)))

    def test_short_panel_and_nonfinite_fail(self):
        with self.assertRaises(ValueError):
            stable_ten(np.zeros(9, int), np.arange(9), np.ones(9), np.ones(9))
        with self.assertRaises(ValueError):
            stable_ten(
                np.zeros(10, int), np.arange(10), np.ones(10), np.full(10, np.nan)
            )

    def test_policies_and_inventory(self):
        seen = set()
        for name in ("inference", "training"):
            for row in resources.inventory(name):
                self.assertGreater(row["bytes"], 0)
                self.assertRegex(row["sha256"], "^[0-9a-f]{64}$")
                self.assertNotIn(row["path"], seen)
                seen.add(row["path"])
        policy = resources.config("policies")
        self.assertEqual(policy["leader"]["entry"], "overall__primary")
        self.assertEqual(policy["specific_witness"]["dose"]["variant"], "count")
        self.assertEqual(policy["specific_witness"]["dose"]["beta"], 5)
        self.assertEqual(len(policy["broad"]["models"]), 19)
        self.assertEqual(policy["shared"], 2117)
        self.assertTrue(any(p.endswith("/donor.pt") for p in seen))

    def test_restore_refuses_collisions_and_detects_bad_bytes(self):
        raw = b"demo"
        m = {
            "format": 1,
            "role": "inference",
            "files": [
                dict(path="d/file", bytes=4, sha256=hashlib.sha256(raw).hexdigest())
            ],
        }
        with (
            TemporaryDirectory() as root,
            patch.object(resources, "config", return_value=m),
        ):
            z = Path(root) / "test.zip"
            out = Path(root) / "out"
            with zipfile.ZipFile(z, "x") as arc:
                arc.writestr("d/file", raw)
                arc.writestr("_AIGIS_INVENTORY.json", json.dumps(m))
            resources.restore(z, out)
            self.assertEqual(resources.verify(out)["files"], 1)
            with self.assertRaises(FileExistsError):
                resources.restore(z, out)
            (out / "d/file").write_bytes(b"DEMO")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                resources.verify(out)
            m["files"][0]["path"] = "../outside"
            with self.assertRaises(ValueError):
                list(resources.inventory())

    def test_cli_order_and_failure(self):
        with TemporaryDirectory() as root, patch.object(cli, "Predictor") as model:
            result = Path(root) / "answer"
            args = [
                "--root",
                root,
                "--configuration",
                "both",
                "--smiles",
                "CCO",
                "--smiles",
                "C",
                "--output",
                str(result),
            ]
            model.return_value.predict_many.return_value = [{"x": 2}, {"x": 1}]
            cli.main(args)
            rows = [json.loads(l) for l in result.read_text().splitlines()]
            self.assertEqual(
                [(x["smiles"], x["x"]) for x in rows], [("CCO", 2), ("C", 1)]
            )
            self.assertFalse(result.with_name("answer.partial").exists())
            model.return_value.predict_many.return_value = [{"x": 2}]
            args[-1] = str(Path(root) / "bad")
            with self.assertRaises(RuntimeError):
                cli.main(args)
            self.assertFalse(Path(args[-1]).exists())

    def test_batch_iterator_keeps_input_order(self):
        test = object.__new__(Predictor)
        test._batch = lambda values: values
        self.assertEqual(
            list(test.predict_many(iter("abcde"), batch_size=2)), list("abcde")
        )
        with self.assertRaises(ValueError):
            list(test.predict_many("CC"))


if __name__ == "__main__":
    unittest.main()
