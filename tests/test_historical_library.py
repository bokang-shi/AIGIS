"""Transport-only receipts. No measured data, CUDA or model weights are required."""
import csv
import importlib.util
from pathlib import Path
import tempfile
import unittest

from scripts import historical_library as ctl


def structure(ids):
    return dict(mode=ctl.JOINT, objective="balanced", response=False, coverage="established",
                queries=[{"query_id": k, "smiles": "CO" if i % 2 else "CC"} for i, k in enumerate(ids)])


class Limits(unittest.TestCase):
    def test_molecular_and_library_limits_are_separate(self):
        data = structure(map(str, range(5_120)))
        parts = list(ctl.pieces(data, 160))
        self.assertEqual((len(parts), parts[-1][2]), (32, 5_120))
        for _, first, last, doc in parts:
            self.assertEqual(last - first, 160)
            self.assertEqual(doc["mode"], ctl.INDEPENDENT)
        for width in (159, 161, 0, False, 1.0):
            with self.assertRaises(ValueError):
                list(ctl.pieces(data, width))
        with self.assertRaises(ValueError):
            list(ctl.pieces(structure(map(str, range(5_121))), 160))

    def test_specialist_only(self):
        doc = structure(["a", "b"])
        for invalid in (dict(mode=ctl.INDEPENDENT), dict(response=True), dict(coverage="reviewed"),
                        dict(objective="selective"), dict(predictions=[])):
            with self.assertRaises(ValueError):
                ctl.parse(dict(doc, **invalid))


@unittest.skipUnless(importlib.util.find_spec("rdkit"), "requires RDKit for canonical structures")
class WholeLibrary(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.plan = self.root / "operator"
        self.source = self.root / "input.json"
        self.doc = structure(["item-1", "item-2", "item-3"])
        ctl.put(self.source, self.doc)
        self.pin = ctl.split(self.source, self.plan, 2)
        self.blocks = [self.plan / f"block-{i:03d}" for i in range(2)]
        self.receipts = [self.bridge(folder) for folder in self.blocks]

    def bridge(self, folder):
        req = ctl.Request.parse(ctl.checked_json((folder / "input.json").read_bytes()))
        path = folder / "prefix"
        (path / "frozen").mkdir(parents=True)
        payload = b"metadata fixture only"
        (path / "frozen/input.npz").write_bytes(payload)
        proof = dict(mode="frozen", fold=None, count=req.size, packet={"file": ctl.digest(payload), "bytes": len(payload)},
                     verified={"files": 870, "receipt": "stamp"})
        signature = ctl.put(path / "frozen/request.json", proof)
        receipt = dict(key=dict(held_role=None, paired=False, source=ctl.digest(req.molecules()),
                                resources={"algorithm": "proposal-populations-singleton-v1", "encoding": 1}),
                       labels=0, versions=dict(device="test-device"), molecules=req.size,
                       roles=dict(frozen=dict(request=signature, payload=ctl.digest(payload))))
        return ctl.put(path / "receipt.json", receipt)

    def confirm(self):
        return ctl.seal(self.plan, self.pin, self.receipts, "adaptive", "ordinary")

    def replace_receipt(self, adjust):
        book = self.blocks[-1] / "prefix/receipt.json"
        data = ctl.checked_json(book.read_bytes())
        adjust(data)
        book.write_bytes(ctl.encode(data))
        self.receipts[-1] = ctl.digest(book.read_bytes())

    def test_duplicate_molecules_cross_a_boundary_without_becoming_two_libraries(self):
        pin = self.confirm()
        request, parts, plan, _ = ctl.validate(self.plan / "plan.json", pin)
        self.assertEqual(request.ids, ("item-1", "item-2", "item-3"))
        self.assertEqual(request.smiles[0], request.smiles[-1])
        self.assertEqual(request.mode, ctl.JOINT)
        self.assertEqual([req.size for req, _, _ in parts], [2, 1])
        self.assertTrue(all(req.mode == ctl.INDEPENDENT for req, _, _ in parts))
        self.assertEqual([x["start"] for x in plan["blocks"]], [0, 2])
        with self.assertRaises(FileExistsError):
            self.confirm()

    def test_reused_id_rejected_even_across_blocks(self):
        with self.assertRaises(ValueError):
            ctl.parse(structure(["same", "other", "same"]))

    def test_wrong_held_or_labelled_prefix_is_refused_even_when_resealed(self):
        self.replace_receipt(lambda book: book.update(labels=1))
        with self.assertRaises(ValueError):
            self.confirm()
        self.replace_receipt(lambda book: (book.update(labels=0), book["key"].update(held_role=1)))
        with self.assertRaises(ValueError):
            self.confirm()

    def test_device_mixture_is_refused(self):
        self.replace_receipt(lambda book: book["versions"].update(device="other-device"))
        with self.assertRaises(ValueError):
            self.confirm()

    def test_reordered_or_missing_molecular_blocks_are_refused(self):
        for pins in (self.receipts[::-1], self.receipts[:1], self.receipts * 2):
            with self.assertRaises(ValueError):
                ctl.seal(self.plan, self.pin, pins, "either", "atom22")
        pin = self.confirm()
        plan = self.plan / "plan.json"
        changed = ctl.checked_json(plan.read_bytes())
        changed["blocks"].reverse()
        plan.write_bytes(ctl.encode(changed))
        for expected in (pin, ctl.digest(plan.read_bytes())):
            with self.assertRaises(ValueError):
                ctl.validate(plan, expected)

    def test_modified_prefix_after_sealing_is_rejected(self):
        pin = self.confirm()
        (self.blocks[0] / "prefix/frozen/input.npz").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            ctl.validate(self.plan / "plan.json", pin)

    def test_export_preserves_withheld_queries_without_substitution(self):
        pin = self.confirm()
        path = self.plan / "plan.json"
        req, _, plan, platform = ctl.validate(path, pin)
        # Deliberately artificial IDs exercise the CSV reader only.
        uniprot = [f"TEST{i:02d}" for i in range(10)]
        active = dict.fromkeys(ctl.OPTIONS, uniprot)
        upstream = {k: active[k] for k in ("native", "historical_supply", "historical_either")}
        rows = [dict(query_id=q, status=state, strategies=values)
                for q, state, values in zip(req.ids, ("eligible", "upstream_only", "overlap_guard"),
                                            (active, upstream, {}), strict=True)]
        doc = dict(schema="historical-library-orders-v1", role="fresh", plan=pin, registry=platform,
                   request=req.raw_sha256, canonical=plan["canonical"], policy=plan["policy"], peers=plan["peers"],
                   mode=req.mode, results=rows, labels=0)
        token = ctl.put(self.root / "orders.json", doc)
        report = self.root / "report.json"
        receipt = ctl.put(report, dict(success=True, plan=pin, labels=0, orders=token))
        dest = self.root / "export.csv"
        ctl.export(path, pin, report, receipt, "W_complete__companions", dest)
        with dest.open(newline="") as stream:
            output = list(csv.DictReader(stream))
        self.assertEqual(len(output), 12)
        self.assertEqual([x["status"] for x in output[-2:]], ["upstream_only", "overlap_guard"])
        self.assertEqual([x["uniprot"] for x in output[-2:]], ["", ""])
        with self.assertRaises(ValueError):
            ctl.export(path, pin, report, "0" * 64, "native", self.root / "other.csv")
