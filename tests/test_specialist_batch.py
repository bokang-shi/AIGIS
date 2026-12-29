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

    def test_leader_protected_export_and_existing_companion_crosscheck(self):
        current = [f"A{i:05d}" for i in range(10)]
        partners = {f"A{i:05d}": [] for i in range(12)}
        partners[current[0]] = ["A00010", current[4]]
        admitted = current[:9] + ["A00011"]
        challenged = [current[1], current[0], *admitted[2:]]
        known = dict(starting_order=current, admission=admitted,
                     admission_complete=challenged, admission_complete__companions=challenged)
        issued = tool.frozen_leader(known, partners)
        self.assertEqual(issued, [current[0], "A00010", current[4], *current[1:4], *current[5:9]])
        self.assertEqual(len(set(issued)), 10)
        self.assertEqual(issued[0], current[0])
        with self.assertRaises(ValueError):
            tool.frozen_leader(dict(known, admission_complete__companions=current), partners)
        with self.assertRaises(ValueError):
            tool.frozen_leader(dict(known, admission=challenged), partners)
        for invalid in [current[:-1], current[:9] + [current[1]], current[:9] + ["X00001"]]:
            with self.assertRaises(ValueError):
                tool.add_partners(invalid, partners)

    def test_partner_identity_mask_required(self):
        index = tool.read(tool.INDEX)
        target = index["identity"]
        screen = dict(index=target["sha256"], source=target["source_ligands"],
                      related=target["expanded_rows"], passed=2)
        proof = dict(companion_screen=screen,
                     companions=dict(ledger=index["admission"]["companion_ledger"]))
        tool.check_screen(dict(eligible=2, details=proof), index)
        for changed in (dict(passed=1), dict(index="0" * 64), dict(source=0), dict(related=0)):
            bad = dict(proof, companion_screen=dict(screen, **changed))
            with self.assertRaises(ValueError):
                tool.check_screen(dict(eligible=2, details=bad), index)

    def test_partner_seal_and_stored_statistics(self):
        manifest = tool.read(tool.INDEX)
        helper = tool.digest(Path(tool.__file__).read_bytes().replace(b"\r\n", b"\n"))
        self.assertEqual(manifest["current_helper"], helper)
        aggregate = tool.read(ROOT / "docs/specialist-transfer.json")
        self.assertEqual(aggregate["operator_export_sha256"], helper)
        self.assertEqual(sum(len(a) for m in aggregate["statistics"].values() for a in m.values()), 40)
        for choices in aggregate["statistics"].values():
            for variants in choices.values():
                x = variants["initial"]["overall"]
                y = variants["admission_companions"]
                self.assertEqual(y["overall"]["active1"], x["active1"])
                self.assertEqual(y["overall"]["weak1"], x["weak1"])
                self.assertAlmostEqual(y["overall"]["map10"] - x["map10"], y["paired_map"]["delta"])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "wrong.npz"
            path.write_bytes(b"not an approved file")
            with self.assertRaisesRegex(ValueError, "Wrong partner asset"):
                tool.load_partners(path, path, manifest)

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
