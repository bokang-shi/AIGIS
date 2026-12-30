"""CPU receiver storage checks using synthetic data and no private models."""
from __future__ import annotations

import gc
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import sys
from unittest.mock import patch

import numpy as np

from aigis.release import fast_receiver_store as store
from aigis.release.fast_receiver_stream import stream, _spatial_scores
from aigis.release.fast_receiver_top import Partition


class ReceiverCacheTests(unittest.TestCase):
    def test_spatial_tiles_match_unpartitioned_product(self):
        def scores(a, b):
            values = a @ b.T
            values *= 131072.
            np.rint(values, out=values)
            return (values / 131072.).astype(np.float32)

        with TemporaryDirectory() as d:
            generator = np.random.default_rng(123456)
            rows = generator.integers(-524288, 524288, (8865, 64), dtype=np.int32)
            p = Path(d) / "reference.npy"
            np.save(p, rows)
            ref = np.load(p, mmap_mode="r")
            for n in (1, 6):
                q = rows[:n].astype("d") / 524288.
                np.testing.assert_array_equal(_spatial_scores(ref, q, scores),
                                              scores(q, rows.astype("d") / 524288.))
            del ref

    def test_aligned_stream_keeps_order_and_rejects_short_reads(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "bytes"
            path.write_bytes(b"offset" + bytes(range(231)))
            data = []
            for block in stream(path, 6, (13, 77, 100, 40, 1)):
                self.assertEqual(block.ctypes.data % 64, 0)
                data.append(bytes(block))
            self.assertEqual(b"".join(data), bytes(range(231)))
            with self.assertRaisesRegex(ValueError, "Truncated"):
                list(stream(path, 6, (231, 1)))

    @unittest.skipUnless(np.__version__ == "1.26.4", "Needs the historical nomination interpreter")
    def test_partition_protocol_preserves_training_ties_across_calls(self):
        from aigis.phase15.witness.features import top14
        with Partition(sys.executable) as helper:
            for a in (np.ones((1, 2637), dtype="f"), np.arange(9 * 2637).reshape(9, -1) % 8):
                np.testing.assert_array_equal(helper(a), top14(a))

    def test_unverified_gpu_error_restarts_the_whole_tile_on_cpu(self):
        """A failing optional conversion may never leak a partially filled tensor."""
        from aigis.release import fast_receiver_stream as tiles
        from unittest.mock import Mock
        cpu_answer = object()
        helper = Mock()
        source = SimpleNamespace(DONORS=8192, OFFER=32)
        query = SimpleNamespace(shape=(2, 640), ndim=2,
                                device=SimpleNamespace(type="cpu"))

        class FakeQuery:
            shape, ndim, device = query.shape, query.ndim, query.device
            def __len__(self):
                return self.shape[0]

        with TemporaryDirectory() as d:
            path = Path(d) / "bank.npy"
            np.save(path, np.zeros((9, 640), np.float16))
            bank = np.load(path, mmap_mode="r")
            with (patch.dict(sys.modules, {"torch": Mock(), "acquisition_tile20": source}),
                  patch.object(tiles, "_products", side_effect=[RuntimeError(), cpu_answer]) as products):
                self.assertIs(tiles.finite_tile(FakeQuery(), bank, gpu=helper), cpu_answer)
                self.assertEqual(products.call_count, 2)
                self.assertIs(products.call_args_list[0].args[-1], helper)
                self.assertIsNone(products.call_args_list[1].args[-1])
                helper.disable.assert_called_once_with("replayed_on_cpu")
            bank._mmap.close()

    def test_donor_prefetch_follows_actual_capture_and_restores_the_reader(self):
        from aigis.release.fast_receiver_shared import _overlapping_process
        from unittest.mock import Mock
        worker = Mock(side_effect=lambda g, t, **kw: (g.tobytes(), t.tobytes()))
        node = SimpleNamespace(reference=worker)
        modules = {"torch": SimpleNamespace(get_float32_matmul_precision=lambda: "highest"),
                   "fixed_views20": SimpleNamespace(stage=lambda _: node)}
        graph = np.array([[0., 3.]], dtype="f")
        text = np.ones((1, 3), dtype="f")

        def process(ctx, *, role):
            # The signed reader normally receives exactly the original view.
            # A changed view must be searched again, even when only a sign bit differs.
            return node.reference(ctx.actual, ctx.text)

        with patch.dict(sys.modules, modules):
            timings = {}
            wrapped = _overlapping_process(SimpleNamespace(process=process), timings)
            self.assertEqual(wrapped(SimpleNamespace(graph=graph, text=text, actual=graph), role=None),
                             (graph.tobytes(), text.tobytes()))
            self.assertEqual(worker.call_count, 1)
            self.assertIn("donor_wait", timings)
            updated = graph.copy()
            updated[0, 0] = -0.
            self.assertEqual(wrapped(SimpleNamespace(graph=graph, text=text, actual=updated), role=None),
                             (updated.tobytes(), text.tobytes()))
            self.assertEqual(worker.call_count, 3)
            self.assertIs(node.reference, worker)

    def test_supplement_is_optional_and_bound_to_the_imported_archive(self):
        from aigis.release import fast_receiver_history as supplement
        with (TemporaryDirectory() as d,
              patch.object(supplement, "_runtime", return_value={"profile": 7}),
              patch.object(supplement, "_TOPOLOGY", ()),
              patch.object(supplement, "_N", 3),
              patch.object(supplement, "_COLUMNS", (5, 3))):
            root, cache, base, verified = self.fixture(Path(d))
            folder = cache / "history"
            folder.mkdir()
            for name, count in (("history.bin", supplement._bytes()), ("topology.bin", 32)):
                (folder / name).write_bytes(bytes(count))

            def record(name):
                path = folder / name
                return dict(sha256=store._sha(path), stat=store._stat(path))

            info = dict(schema=supplement._SCHEMA, tables=base, runtime={"profile": 7},
                        topology=dict(sources={}, **record("topology.bin")), **record("history.bin"))
            manifest = folder / "manifest.json"
            manifest.write_text(json.dumps(info))
            pin = store._sha(manifest)
            self.assertIsNone(store.Tables(root, cache, base, verified).history)
            tables = store.Tables(root, cache, pin, verified)
            self.assertEqual([a.shape for a in tables.history.arrays], [(3, 5), (3, 3)])
            self.assertFalse(tables.history.arrays[1].flags.writeable)
            del tables
            gc.collect()
            (folder / "history.bin").write_bytes(bytes(32))
            with self.assertRaisesRegex(ValueError, "Changed frozen transfer archive"):
                store.Tables(root, cache, pin, verified)
            # The original manifest must still work after a faulty optional extension.
            self.assertIsNone(store.Tables(root, cache, base, verified).history)
            gc.collect()

    @unittest.skipUnless(sys.platform == "win32", "Requires Windows direct reads")
    def test_direct_reader_skips_headers_and_matches_file_tail(self):
        from aigis.release.fast_receiver_io import reads

        with TemporaryDirectory() as d:
            path = Path(d) / "blocks.bin"
            raw = np.random.default_rng(15231).bytes(1297936)
            path.write_bytes(raw)
            sizes = [256, 8240, 65536, 65536, 45683, 256]
            sizes.append(len(raw) - sum(sizes) - 128)
            try:
                result = b"".join(bytes(v) for v in reads(path, 128, sizes))
            except OSError as exc:
                self.skipTest(f"Host file system does not provide direct reads ({exc})")
            self.assertEqual(result, raw[128:])
            with self.assertRaises(ValueError):
                list(reads(path, 128, [len(raw)]))

    def test_dose_reuses_only_exact_integer_intersections(self):
        from aigis.phase15.molecular import dose
        from aigis.release.fast_receiver_dose import shared_votes

        rng = np.random.default_rng(17231)
        lane = object.__new__(dose._Lane)
        lane.packed = rng.integers(256, size=(120, 5, 256), dtype="u1")
        lane.counts = dose._weight(lane.packed)
        lane.pair = np.repeat(np.arange(70), rng.integers(1, 11, 70))
        lane.lookup = rng.integers(len(lane.packed), size=len(lane.pair))
        lane.weight = rng.random(len(lane.pair), dtype="f")
        lane.dose = rng.standard_normal(len(lane.pair), dtype="f")
        cache = {}
        fast = shared_votes(dose._Lane.votes, cache)
        fp = lane.packed[:8].copy()
        for i in range(6):
            if i == 4:
                fp[1] = lane.packed[31]
            pairs = np.stack([rng.choice(90, 45, replace=False) for _ in fp])
            for method in ("count", "raw"):
                reference = lane.votes(fp, pairs, method)
                candidate = fast(lane, fp, pairs, method)
                self.assertEqual(reference.tobytes(), candidate.tobytes())

    def test_prewarm_deduplicates_and_limits_the_working_set(self):
        from aigis.release.fast_receiver_preload import prefetch

        p = np.zeros((1 << 20,), np.uint8)
        x = np.zeros((2 << 20,), np.uint8)
        y = np.zeros((3 << 20,), np.uint8)

        def tensor(raw):
            storage = SimpleNamespace(nbytes=lambda: raw.nbytes, data_ptr=lambda: raw.ctypes.data)
            return SimpleNamespace(device=SimpleNamespace(type="cpu"), untyped_storage=lambda: storage)

        mdl = SimpleNamespace(parameters=lambda: [tensor(p), tensor(p)])
        transfer = SimpleNamespace(original=SimpleNamespace(embeddings=[tensor(x)]))
        stack = SimpleNamespace(models={"models": [mdl]}, transfer=transfer)
        bank = SimpleNamespace(packed=y)
        review = SimpleNamespace(primary=stack, secondary=stack)
        session = SimpleNamespace(engine=SimpleNamespace(_refinement=review),
                                  fast=SimpleNamespace(anchor=bank, extra=bank))
        with patch("ctypes.WinDLL", create=True) as factory:
            hint = factory.return_value.PrefetchVirtualMemory
            hint.return_value = 1
            self.assertEqual(prefetch(session), p.nbytes)
            self.assertEqual(hint.call_args.args[1], 1)
            self.assertEqual(prefetch(session, extra=True), p.nbytes + x.nbytes + y.nbytes)
            self.assertEqual(hint.call_args.args[1], 3)
            hint.return_value = 0
            self.assertEqual(prefetch(session), 0)

    def test_vector_prefetch_compares_full_query_bytes(self):
        from unittest.mock import Mock
        from aigis.release.fast_receiver_overlap import VectorTile

        library = object()
        query = np.zeros((1, 15), dtype=np.float16)
        fallback = Mock(return_value="fresh")
        clock = {}
        fake = SimpleNamespace(equal=np.array_equal, uint8=np.uint8)
        tile = VectorTile(None, None, clock, fallback)
        with patch.dict(sys.modules, {"torch": fake}):
            for correct in (True, False):
                prior = query.copy()
                if not correct:
                    prior[0, 0] = -0.
                tile.pending = Mock()
                tile.pending.result.return_value = (
                    .5, {id(library): (library, prior, "prefetched")})
                self.assertEqual(tile.take(query, library), "prefetched" if correct else "fresh")
                self.assertFalse(tile.cached)
        self.assertEqual(clock["finite_replays"], 1)
        self.assertEqual(fallback.call_count, 1)
        self.assertEqual(clock["finite_prefetch"], 1.)

    def test_panel_history_is_shared_but_support_is_recomputed(self):
        from aigis.release.fast_receiver_repeat import _votes
        from aigis import phase17
        from unittest.mock import Mock

        engine = SimpleNamespace(net=object(), embeddings=[object()], device="cpu",
                                 history=SimpleNamespace(pos=7, neg=3))
        batch = np.arange(6).reshape(3, 2)
        markers = {"multiview": 13, "chem": 7, "select": 2}
        field_order = ("chem", "select", "multiview")
        def support(indices, sim, positive, weak, targets):
            return indices + sim + positive - weak + targets
        memory = SimpleNamespace(support=support)
        def gather(values):
            return {k: np.vstack([v[k] for v in values]) for k in field_order}
        def fresh(owner, ids, packed, graph, text):
            values = []
            for j in range(len(ids)):
                values.append({k: memory.support(np.array([[num]]), np.array([[j]]),
                                                 owner.history.pos, owner.history.neg, ids[j:j+1])
                               for k, num in markers.items()})
            return gather(values)

        model = Mock(side_effect=fresh)
        with (patch.dict(sys.modules, {"panel_support20": SimpleNamespace(gather=gather)}),
              patch.object(phase17, "memory", memory, create=True)):
            use = _votes(model)
            use(engine, batch, batch, batch, batch)
            engine.history = SimpleNamespace(pos=9, neg=12)
            revised = batch[:, ::-1]
            expected = fresh(engine, revised, batch, batch, batch)
            result = use(engine, revised, batch, batch, batch)
            self.assertEqual(model.call_count, 1)
            for key in field_order:
                np.testing.assert_array_equal(expected[key], result[key])
            use(engine, revised, batch + 1, batch, batch)
            self.assertEqual(model.call_count, 2)
            self.assertIs(memory.support, support)

    def test_native_build_reuse_requires_the_exact_compiler_and_flags(self):
        from aigis.release import fast_receiver_preload as preload
        from concurrent.futures import Future

        with TemporaryDirectory() as d:
            work = Path(d)
            source = work / "synthetic.cpp"
            source.write_bytes(b"test")
            compiled = work / "result.bin"
            compiled.write_bytes(b"stand-in bytes")
            target = work / "loaded.bin"
            compiler = object.__new__(preload.Compiler)
            compiler.binary = Path(sys.executable).resolve()
            future = Future()
            future.set_result(compiled)
            compiler.pending = {source: ({"stat": store._stat(source)}, ("-O3",), future)}
            command = [sys.executable, "-O3", str(source), "-o", str(target)]
            with patch.object(preload.subprocess, "run") as ordinary:
                changed = list(command)
                changed[1] = "-O2"
                compiler.run(changed, check=True)
                ordinary.assert_called_once_with(changed, check=True)
                self.assertFalse(target.exists())
                self.assertEqual(compiler.run(command, check=True).returncode, 0)
                self.assertEqual(target.read_bytes(), compiled.read_bytes())
                self.assertEqual(ordinary.call_count, 1)

    def fixture(self, folder):
        config = folder / "specialist.json"
        private = folder / "private"
        private.mkdir()
        cache = folder / "cache"
        cache.mkdir()
        source = private / "archive.npz"
        destination = np.arange(512 * 321, dtype="<f4").reshape(512, 321)
        np.savez_compressed(source, c=destination, f=np.asfortranarray(destination), meta=11)
        records = {source.name: dict(sha256=store._sha(source), stat=store._stat(source))}
        proof = folder / "verified.json"
        proof.write_text(json.dumps(dict(files=records)))
        config.write_text(json.dumps(dict(assets=str(private), verified_sha256=store._sha(proof))))
        donors = cache / "donors.json"
        donors.write_bytes(b"{}")
        mocked = patch.object(store, "_ARCHIVES", (source.name,))
        self.addCleanup(mocked.stop)
        mocked.start()
        with patch.object(store.shutil, "disk_usage", return_value=SimpleNamespace(free=20 << 30)):
            digest = store._tables(config, cache, store._sha(donors))
        return private, cache, digest, records

    def test_arrays_readonly_byte_identical_and_local_to_setup(self):
        with TemporaryDirectory() as d:
            settings = self.fixture(Path(d))
            tables = store.Tables(*settings)
            path = settings[0] / "archive.npz"
            for key in ("c", "f"):
                with np.load(path, allow_pickle=False) as data:
                    expected = data[key]
                    with tables.reading():
                        x = data[key]
                        self.assertFalse(x.flags.writeable)
                        self.assertEqual(x.dtype, expected.dtype)
                        self.assertEqual(x.tobytes(), expected.tobytes())
                        self.assertEqual(x.strides, expected.strides)
                        self.assertEqual(int(data["meta"]), 11)
                    self.assertTrue(data[key].flags.writeable)
                    del x
            del tables
            gc.collect()

    def test_changed_cache_and_changed_source_rejected(self):
        with TemporaryDirectory() as d:
            root, cache, digest, records = self.fixture(Path(d))
            with self.assertRaisesRegex(ValueError, "manifest"):
                store.Tables(root, cache, "0" * 64, records)
            bank = cache / "tables/arrays.bin"
            with bank.open("ab") as f:
                f.write(b"?")
            with self.assertRaisesRegex(ValueError, "historical tables"):
                store.Tables(root, cache, digest, records)
        with TemporaryDirectory() as d:
            root, cache, digest, records = self.fixture(Path(d))
            with (root / "archive.npz").open("ab") as f:
                f.write(b"?")
            with self.assertRaisesRegex(ValueError, "Changed receiver inputs"):
                store.Tables(root, cache, digest, records)
            gc.collect()


if __name__ == "__main__":
    unittest.main()
