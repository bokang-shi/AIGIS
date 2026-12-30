"""Small deterministic fixtures for the optional Windows Reviewed worker."""
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from aigis.release import fast_reviewed as fast
from aigis.release import fast_reviewed_cache as cache
from aigis.release import local_reviewed


class ReviewedTest(unittest.TestCase):
    def test_exact_search_with_duplicates_and_empty_channels(self):
        rng = np.random.default_rng(291)
        bank = rng.integers(0, 256, (257, 5, 256), dtype="u1")
        bank[0] = 0
        bank[1:7] = bank[7]
        bank[:, 3] = 0
        chem = NS(fp=bank, pop=np.unpackbits(bank, axis=2).sum(2), device="cpu")
        scan = fast._Ligands(chem, NS(fp=bank, dev="cpu"))
        for q in (bank[0], bank[7], bank[18]):
            common = np.unpackbits(q & bank, axis=2).sum(2).astype("f4")
            union = np.unpackbits(q | bank, axis=2).sum(2).astype("f4")
            expected = common / union.clip(1)
            np.testing.assert_array_equal(scan.similarities(q), expected)
            np.testing.assert_array_equal(scan.similarities(q.copy()), expected)
        self.assertEqual((scan.scans, scan.shared), (3, 3))
        scan.clear()
        self.assertEqual(scan.scans, 0)
        with self.assertRaisesRegex(ValueError, "identical"):
            fast._Ligands(chem, NS(fp=bank.copy(), dev="cpu"))
        with self.assertRaisesRegex(ValueError, "layout"):
            fast._intersections(bank, bank[0].astype("i4"))

    def test_fingerprint_index_resolves_every_digest_collision(self):
        bank = np.zeros((4, 5, 256), dtype="u1")
        bank[1, 0, 0] = bank[1, 0, 8] = 3
        bank[2, 1, 0] = bank[2, 1, 8] = 5
        probe = bank[1:3].copy()
        probe[0, 1, 0] = probe[0, 1, 8] = 8
        for subset in (np.array([1, 2]), np.array([False, True, True, False]), None):
            index = fast._FingerprintIndex(bank, subset)
            np.testing.assert_array_equal(index.flags(probe), np.eye(2, 5, dtype=bool))
        missing = fast._FingerprintIndex(bank, np.array([1]))
        self.assertFalse(missing.flags(probe)[1].any())

    def test_receiver_cache_defensive_copy(self):
        calls = []
        original = np.ones((1, 384), dtype="f4")

        def prepare(row):
            calls.append(True)
            return {"row": row.copy()}

        shared = fast._share_receiver(prepare)
        shared(original)["row"][0, 0] = 100
        np.testing.assert_array_equal(shared(original.copy())["row"], original)
        shared(original + 1)
        shared.clear()
        shared(original + 1)
        self.assertEqual(len(calls), 3)

    def test_single_projection_keeps_original_recipient_columns(self):
        class Geometry:
            def project(self, raw, rows, recipients):
                block = np.zeros((6, 192, 1590), dtype="f")
                n = len(raw[0])
                block[:, :n] = raw[0][None]
                result = (block.reshape(-1, 1590) @ self.weights.T).reshape(6, 192, 384)
                return result[:, rows, recipients]

        rng = np.random.default_rng(11205)
        geo = Geometry()
        geo.weights = rng.standard_normal((384, 1590), dtype=np.float32)
        project = fast._single_projections(geo.project)
        for n in (1, 1, 2):
            raw = [rng.standard_normal((n, 1590), dtype=np.float32)]
            rows = np.arange(10) % n
            recipients = rng.choice(384, 10, replace=False)
            np.testing.assert_array_equal(project(raw, rows, recipients),
                                          geo.project(raw, rows, recipients))

    def test_spatial_preparation_checks_row_identity_and_clears_buffers(self):
        calls = []

        def featurize(smiles, proximity):
            rows = np.arange(len(smiles), dtype="u1")
            bits = np.broadcast_to(rows[:, None, None], (len(rows), 5, 256))
            physical = np.broadcast_to(rows[:, None], (len(rows), 32)).astype("f")
            return bits, physical, None

        def score(bits, physical):
            calls.append(len(bits))
            return bits[:, 0, :1].astype("f") + physical[:, :1]

        parent = NS(spatial=NS(score=score, featurize=featurize), projected=NS(score=score))
        shared = fast._Spatial(parent)
        rows = [("a", "one"), ("b", "two"), ("c", "three")]
        bits, fields, _ = featurize(rows, False)

        def run(items):
            self.assertEqual(rows, items)
            one = parent.spatial.score(bits[1:2], fields[1:2])
            different = parent.spatial.score(bits[1:2], fields[1:2] + 1)
            return one.item(), different.item()

        self.assertEqual(shared.bind(run)(rows), (2., 3.))
        self.assertEqual(calls, [3, 3, 1, 1, 1])
        self.assertFalse(shared.answers)

    def test_reuse_bound_to_full_ordered_input_and_request(self):
        work = fast.ReviewedEngine.__new__(fast.ReviewedEngine)
        work._memo = {}
        work._input = work._output = None
        work.worker = NS()
        work.ligands = work.receiver = NS(clear=lambda: None)
        log = []
        ops = work._stage("library", lambda rows: log.append(rows) or rows, reuse=True)

        def run(worker, req):
            return ops(req.tsv()), req.raw_sha256

        work.batch = NS(compute=run, JOINT="Joint Prediction")
        for rows, request_id in [(b"a\nb", "id1"), (b"a\nb", "id2"), (b"a\nb", "id2"),
                                 (b"b\na", "id3"), (b"b\nc", "id4")]:
            q = NS(tsv=lambda: rows, raw_sha256=request_id, response=False, mode="Independent Prediction")
            self.assertEqual(work.compute(q), (rows, request_id))
        self.assertEqual(log, [b"a\nb", b"b\na", b"b\nc"])

    def test_operator_cache_requires_an_external_pin(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / cache._MANIFEST).write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "pin"):
                cache._Cache(base, "0" * 64, base)
            with patch.object(local_reviewed, "supported"):
                with self.assertRaisesRegex(ValueError, "pinned"):
                    local_reviewed.ReviewedSession(None, optimized=True, cache=base)
                with self.assertRaisesRegex(ValueError, "pinned"):
                    local_reviewed.ReviewedSession(None, cache=base, cache_sha256="a" * 64)

    def test_operator_file_content_verification(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            target = base / "operators"
            writer = cache._Cache(target, None, base)
            for name in cache._FIELDS:
                writer._array(name, np.arange(5, dtype="i4"))
            manifest = target / cache._MANIFEST
            manifest.write_text(cache.json.dumps(writer.info), encoding="utf-8")
            reader = cache._Cache(target, sha256(manifest.read_bytes()).hexdigest(), base)
            self.assertFalse(reader._array("weights").flags.writeable)
            (target / "links.npy").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Changed"):
                reader._array("links")

    @unittest.skipUnless(find_spec("torch"), "auxiliary torch environment")
    def test_dated_update_integer_kernels_and_response_projection(self):
        import torch

        rng = np.random.default_rng(101)
        rows = rng.integers(0, 256, (214, 5, 256), dtype="u1")
        pack = dict(packed=rows, targets=np.arange(214), reference=np.arange(214),
                    assignment=np.zeros(214, "i2"), labels=rng.integers(-1, 2, 214))
        model = fast._PackedUpdate(pack)
        actual = model.kernels(rows[:4], model.bank)
        unpacked = torch.as_tensor(np.unpackbits(rows, axis=2)).double()
        historical = unpacked.transpose(0, 1).contiguous()
        population = historical.sum(2).T.float()
        response = fast._mixture(rows[:4], rows, population)[0]
        for j, weight in enumerate((.36, .18, .18, .14, .14)):
            q = unpacked[:4, j]
            shared = (q @ historical[j].T).float()
            denom = q.sum(1).float()[:, None] + historical[j].sum(1).float() - shared
            value = shared / denom.clamp_min(1)
            if j == 0:
                expected = weight * value
                radius = peak = value
            else:
                expected.add_(value, alpha=weight)
                peak = torch.maximum(peak, value)
        for got, wanted in zip(actual, (expected, radius, peak), strict=True):
            self.assertTrue(torch.equal(got, wanted))
        self.assertTrue(torch.equal(response, expected))

    @unittest.skipUnless(find_spec("torch"), "auxiliary torch environment")
    def test_cpu_half_lane_product_matches_original(self):
        import torch

        if (torch.__version__.split("+")[0] != "2.9.1"
                or torch.backends.cpu.get_cpu_capability() != "AVX512"):
            self.skipTest("different numerical CPU kernel")
        rng = torch.Generator().manual_seed(2578)
        edges = torch.randn((2, 1593, 1024), generator=rng).half()
        graph = fast._Graph(edges)
        for size in (1, 6, 16):
            rows = torch.rand((size, 1593), generator=rng).argsort(1)[:, :64]
            weights = torch.zeros(2, size, 1593)
            weights.scatter_(2, rows[None].expand(2, -1, -1),
                             torch.randn((2, size, 64), generator=rng))
            weights = weights.half()
            self.assertTrue(torch.equal(graph.product(weights, edges), torch.bmm(weights, edges)))


if __name__ == "__main__":
    unittest.main()
