"""Public request and integrity checks. No private model, process or HPC access."""
import argparse
from contextlib import redirect_stdout
import hashlib
import importlib.util
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("specialist_batch", ROOT / "scripts" / "specialist_batch.py")
tool = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tool)


def case(name="single"):
    return ROOT / "examples" / "research" / (name + ".json")


class PrivatePlan(unittest.TestCase):
    def test_mixed_strategies_keep_input_files_in_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "operator.json"
            args = argparse.Namespace(model="agreement", accelerated=True,
                                      inputs=[case(), case("library")], bridge=[], output=dest)
            out = StringIO()
            with redirect_stdout(out):
                tool.prepare(args)
            plan = tool.read(dest, out.getvalue().split()[0])
            self.assertEqual(plan["model"], "agreement")
            self.assertTrue(plan["accelerated"])
            self.assertEqual(len(plan["requests"]), 2)
            for item, expected in zip(plan["requests"], args.inputs, strict=True):
                self.assertEqual(Path(item["source"]), expected)
                self.assertEqual(item["sha256"], hashlib.sha256(expected.read_bytes()).hexdigest())
            with self.assertRaises(FileExistsError):
                tool.prepare(args)
            with self.assertRaises(ValueError):
                tool.read(dest, "0" * 64)

    def test_wrong_profile_and_unknown_fields(self):
        source = tool.read(case())
        for change in [dict(response=True), dict(objective="selective"), dict(coverage="reviewed"),
                       dict(mode="Joint Prediction"), dict(unknown=True), dict(queries=[]),
                       dict(queries=source["queries"] * 2)]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                tool.request(dict(source, **change), "kernel")
        with self.assertRaises(ValueError):
            tool.decode(b'{"same":1,"same":2}')

    def test_no_caller_supplied_role_or_prediction_archive(self):
        for extension in [dict(role=0), dict(orders=[]), dict(labels=[]), dict(bridge="archive")]:
            with self.subTest(extension=extension), self.assertRaises(ValueError):
                tool.request(dict(tool.read(case()), **extension), "historical")

    def test_historical_requires_matching_frozen_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            args = argparse.Namespace(model="historical", accelerated=False, inputs=[case()],
                                      bridge=[], output=path / "batch.json")
            with self.assertRaises(ValueError):
                tool.prepare(args)
            book = dict(labels=0, roles={"frozen": {}}, key={"held_role": 0, "paired": False}, molecules=1)
            payload = json.dumps(book).encode()
            (path / "receipt.json").write_bytes(payload)
            args.bridge = [(path, tool.digest(payload))]
            with self.assertRaises(ValueError):
                tool.prepare(args)
            self.assertFalse(args.output.exists())


if __name__ == "__main__":
    unittest.main()
