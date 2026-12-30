"""Public, deterministic tests for the optional learned front end. No fitted assets."""
from io import BytesIO
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from aigis.release.fast_encoder import FastEncoder, _Tree, _share_broad
from aigis.release.fast_encoder_heads import _offsets
from aigis.release.fast_encoder_replay import Messages
from aigis.release.fast_encoder_sources import _bind, _split
from aigis.release.fast_encoder_graph import GraphCache, _sequential, _subset
from aigis.release.fast_encoder_nomination import _read, _write
from aigis.release.fast_encoder_project import _Bank
from aigis.release.fast_encoder_search import Search, TARGETS, nomination_inputs, supports


def _counts(a):
    return np.unpackbits(a, axis=-1).sum(-1).astype("f")


def _reference(data):
    padding = -len(data) % 16
    rows = np.pad(data, ((0, padding), (0, 0), (0, 0)))
    # Nonzero physical padding tests that logical row count controls every maximum.
    rows[len(data):] = 255
    b = rows.view("u8").reshape(-1, 16, 5, 32).transpose(2, 0, 3, 1).copy()
    return len(data), b, _counts(rows).T.copy()


@unittest.skipUnless(shutil.which("g++") and sys.byteorder == "little", "requires local C++17 compiler")
class SearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.library = Search()

    @classmethod
    def tearDownClass(cls):
        cls.library.close()

    def test_mapped_bank_keeps_identity_and_can_be_released(self):
        from contextlib import contextmanager

        closed = []

        class Ref:
            identity = 10
            stamp = 10

            def stat(self):
                return self.stamp

            @contextmanager
            def opened(self):
                try:
                    yield object()
                finally:
                    closed.append(True)

        ref = Ref()
        try:
            with self.library._reference("W", ref, True) as a:
                pass
            with self.library._reference("W", ref, True) as b:
                self.assertIs(a, b)
            ref.stamp = 11
            with self.assertRaisesRegex(ValueError, "mapping"):
                self.library._reference("W", ref, True)
            self.assertEqual(closed, [])
        finally:
            self.library.release_references()
        self.assertEqual(closed, [True])

    def test_ligand_and_target_search_ties_shards_and_partial_tiles(self):
        rng = np.random.default_rng(2048)
        db = rng.integers(0, 256, (209, 5, 256), dtype="u1")
        db[:194] = db[0]  # tie spans both 128 and 192 ligand cutoffs
        queries = rng.integers(0, 256, (6, 5, 256), dtype="u1")
        queries[0] = db[0]
        queries[1] = 255
        ref = _reference(db)
        ptr = np.arange(len(db) + 1, dtype="i4") * 2
        signed = rng.integers(-5, 5, len(db) * 2, dtype="i2")
        bank = ptr, signed
        for k, nt in ((128, 1), (192, 5)):
            ids, values, nearest, target = self.library.scan(ref, queries, bank, k, nt)
            for i, row in enumerate(queries):
                common = _counts(db & row)
                mass = _counts(db) + _counts(row)
                dice = (common + common) / np.maximum(mass, 1)
                expected = np.zeros(len(db), "f")
                for column in dice.T:
                    expected += column
                top = np.argsort(-expected, kind="stable")[:k]
                m = np.argsort(-dice[:, 0], kind="stable")[:32]
                np.testing.assert_array_equal(ids[i], np.r_[top, m])
                np.testing.assert_array_equal(values[i], np.r_[expected[top] * np.float32(.2), dice[m, 0]])
                direct = common[:, 0] / np.maximum(mass[:, 0] - common[:, 0], 1)
                self.assertEqual(nearest[i], direct.max())
                for t in np.unique(signed):
                    cols = np.flatnonzero(signed == t) // 2
                    pair = np.sort(expected[cols])[-2:][::-1] * np.float32(.2)
                    slot = t if t >= 0 else TARGETS - t - 1
                    np.testing.assert_array_equal(target[i, slot], np.r_[pair, dice[cols, 0].max()])
        with self.assertRaisesRegex(ValueError, "layout"):
            self.library.scan(ref, queries, (ptr[:-1], signed), 128, 2)

    def test_unavailable_device_keeps_both_exact_banks(self):
        rng = np.random.default_rng(67)
        data = rng.integers(0, 256, (225, 5, 256), dtype="u1")
        ptr = np.arange(len(data) + 1, dtype="i4")
        signed = rng.integers(-6, 6, len(data), dtype="i2")
        args = _reference(data), data[:64].copy(), (ptr, signed), 192, 1
        expected = self.library.scan(*args)
        observed = []
        self.library.device = SimpleNamespace(scan=lambda *inputs: observed.append(len(inputs[1])))
        try:
            actual = self.library.scan(*args)
        finally:
            self.library.device = None
        self.assertEqual(observed, [64])
        for x, y in zip(actual, expected):
            np.testing.assert_array_equal(x, y)

    def test_selecting_packed_rows_preserves_crosswalk_and_all_words(self):
        rng = np.random.default_rng(721)
        data = rng.integers(0, 2**32, (12, 2048), dtype="u4")
        data[rng.random(data.shape) < .64] = 0
        data[2] = 0
        data[5, 0] = 0x80000000
        ids = np.array([8, 1, 9, 3, 6, 11, 5, 0, 2, 7, 10, 4], "i4")
        tiles = []
        for left in range(0, 12, 4):
            sl = slice(left, left + 4)
            tiles.append((ids[sl], *self.library.pack_graph(data[sl].view("f4"))))
        select = np.array([0, 8, 9, 11], "i4")
        chosen = list(_subset(tiles, select, 12, self.library))
        self.assertEqual(len(chosen), 2)
        for (index, layout, words), expected in zip(chosen, ([0, 2], [5, 7])):
            expected_layout, expected_words = self.library.pack_graph(data[expected].view("f4"))
            np.testing.assert_array_equal(index, ids[expected])
            np.testing.assert_array_equal(layout, expected_layout)
            np.testing.assert_array_equal(words, expected_words)
        with self.assertRaises(ValueError):
            list(_subset(tiles, np.array([0, 0]), 12, self.library))

    def test_reject_malformed_packed_byte_offsets(self):
        words = np.arange(10, dtype="i4")
        for start, ends in [([-1], [0, 1]), ([8], [0, 3]), ([0], [0, 2**61]),
                            ([0, 1], [0, 2, 1]), ([0], [1, 2])]:
            with self.subTest(start=start, ends=ends), self.assertRaises(ValueError):
                self.library.gather_graph(words, np.array(start, "i4"), np.array(ends, "i8"))

    def test_packed_graph_roundtrip_preserves_every_word(self):
        words = np.random.default_rng(21).integers(0, 2**32, (9, 2048), dtype="u4")
        words[:, ::3] = 0
        words[0] = 0
        words[1, :4] = [0, 0x80000000, 0x7fc00001, 0x7f800000]
        plan, payload = self.library.pack_graph(words.view("f4"))
        decoded = np.zeros_like(words).reshape(-1, 32)
        for row, (mask, offset) in zip(decoded, plan.reshape(-1, 2).view("u4")):
            hit = (int(mask) & (1 << np.arange(32))) != 0
            row[hit] = payload.view("u4")[offset:int(offset) + hit.sum()]
        np.testing.assert_array_equal(decoded.reshape(words.shape), words)


class EncoderTests(unittest.TestCase):
    def test_release_pages_leaves_gpu_bank_and_nomination_worker_intact(self):
        calls = []
        model = FastEncoder.__new__(FastEncoder)
        model.search = SimpleNamespace(release_references=lambda: calls.append("fingerprint pages"))
        model.graphs = model.helper = object()
        old = model.graphs
        model.shed(graphs=False, helper=False)
        self.assertEqual(calls, ["fingerprint pages"])
        self.assertIs(model.graphs, old)
        self.assertIs(model.helper, old)

    def test_split_only_drops_unused_return_values(self):
        calls = []

        def factory():
            def tag(key, x):
                calls.append((key, x))
                return x + key
            m = SimpleNamespace(raw=lambda x: tag("m", x))
            aux = {"z": lambda x: tag("z", x)}

            def run(x):
                return m.raw(x), {k: f(x) for k, f in aux.items()}

            return run

        callback = factory()
        main, aux = _split(callback, factory)
        self.assertEqual(main("a"), ("am", {}))
        self.assertEqual(aux("b"), ({}, {"z": "bz"}))
        self.assertEqual(calls, [("m", "a"), ("z", "b")])
        self.assertEqual(callback("c"), ("cm", {"z": "cz"}))
        with self.assertRaises(ValueError):
            _split(callback, lambda: None)

    def test_scoped_callable_never_changes_original_globals(self):
        def score(x, minimum=3, *, extra=1):
            return np.maximum(x, minimum) + extra

        scoped = _bind(score, np=SimpleNamespace(maximum=min))
        self.assertEqual(scoped(9), 4)
        self.assertEqual(score(9), 10)
        self.assertIs(score.__globals__["np"], np)
        with self.assertRaises(ValueError):
            _bind(score, obsolete=None)

    def test_broad_sharing_requires_exact_bits_and_preserves_fold_order(self):
        class Tensor:
            device = "cpu"

            def __init__(self, value):
                self.values = np.array([value], "f4")
                self.dtype, self.shape = self.values.dtype, self.values.shape
                self.reshape = self.values.reshape

            def numel(self):
                return self.values.size

            def element_size(self):
                return self.values.itemsize

            def stride(self):
                return self.values.strides

        class Model:
            p = {"scale": 1}

            def __init__(self, data, training=False):
                self.training = training
                self.tensor = Tensor(data)

            def modules(self):
                return [self]

            def state_dict(self):
                return {"a": self.tensor}

        torch = SimpleNamespace(uint8=np.uint8, equal=np.array_equal)
        branch = {"B_3": Model(-0.), "A_8": Model(4.), "C_5": Model(3.)}
        current = {"A": Model(4.), "B": Model(0.), "C": Model(3., training=True)}
        entry = SimpleNamespace(branches=SimpleNamespace(networks=branch),
                                proposal=SimpleNamespace(old=(current,)))
        self.assertEqual(_share_broad(torch, entry, branch), 4)
        self.assertEqual(list(current), ["A", "B", "C"])
        self.assertIs(current["A"], branch["A_8"])
        self.assertIsNot(current["B"], branch["B_3"])
        self.assertIsNot(current["C"], branch["C_5"])

    def test_packed_tiles_do_not_change_logical_row_order(self):
        class Archive:
            def groups(self, targets, budget):
                yield 0, len(targets), list(targets), [budget]

        shape = SimpleNamespace(lookup=np.arange(40))
        worker = SimpleNamespace(archive=Archive(), graphs=SimpleNamespace(rows=[shape, shape]))
        groups = list(FastEncoder._groups(worker, list(range(69)), 125))
        self.assertEqual([(a, b) for a, b, _, _ in groups], [(0, 32), (32, 64), (64, 69)])
        self.assertEqual([i for _, _, rows, _ in groups for i in rows], list(range(69)))
        self.assertTrue(all(budget == [80 * 8192] for _, _, _, budget in groups))
        worker.graphs = None
        self.assertEqual(list(FastEncoder._groups(worker, [1], 125)), [(0, 1, [1], [125])])

    def test_ragged_attention_offsets_keep_query_identity(self):
        block = [SimpleNamespace(q=np.zeros(n, "i4"), base=np.empty(n)) for n in (3, 1, 4)]
        q, offsets = _offsets(block, "base")
        np.testing.assert_array_equal(q, [0, 0, 0, 1, 2, 2, 2, 2])
        np.testing.assert_array_equal(offsets, [0, 3, 4, 8])

    def test_messages_are_always_singleton_forwards(self):
        calls = []

        def predict(x, t, raw, bio, ix):
            calls.append((t.shape, ix.shape))
            x["a"][:] = 0
            return {"y": raw["value"][ix]}

        wrapper = Messages(None, None)
        wrapper._predict = predict
        x = {"a": np.ones((3, 32))}
        ix = np.arange(96).reshape(3, 32)[::-1]
        values = np.arange(96) ** 2
        output = wrapper.predict(x, ix, {"value": values}, None, ix)
        self.assertEqual(calls, [((1, 32), (1, 32))] * 3)
        np.testing.assert_array_equal(output["y"], values[ix])
        self.assertTrue(x["a"].all())

    def test_p23_reduction_order_and_weighting(self):
        # The same ligand may contribute to several receptor observations.
        # Keep the frequency before target filtering, including omitted target 7.
        observations = np.array([[0, 0, 1], [1, 2, 0], [1, 7, 1],
                                 [2, 2, 0], [2, 0, 0], [3, 2, 0]], "i4")
        scores = np.array([.12, .31, .78, .22], "f")
        order = [0, 3, 1, 2]
        targets = np.array([2, 0])

        class Rows:
            def similarities(self, engine, query, chunks):
                return scores[np.concatenate(chunks)]

        def schedule(ids):
            yield ids[:1]
            yield ids[[3, 1]]
            yield ids[[2]]

        bank = _Bank(observations, 4, schedule)
        values, counts = bank.aggregate(None, None, Rows(), targets)
        expected = np.zeros((2, 4, 3), "f")
        for i in order:
            records = observations[observations[:, 0] == i]
            weight = np.array([len(records)], "f") ** -.5
            v = scores[i:i + 1]
            k = np.exp(16.0 * (v - 1.0))
            for _, t, lane in records:
                if t in targets:
                    dest = expected[targets.tolist().index(t), lane]
                    dest[0] = max(dest[0], v[0])
                    dest[1:] += [(k * weight)[0], (k * k * weight)[0]]
        expected[:, :, 1:] = np.log(np.maximum(expected[:, :, 1:], 1.e-20))
        np.testing.assert_array_equal(values, expected)
        self.assertEqual(counts[1, 7], 1)

    def test_signed_population_and_shared_axis(self):
        signed = np.array([0, 2, 2, -1, -1, -3], "i2")
        bank = (np.arange(7), signed)
        support = supports(dict(W=bank, C=bank, B=bank, P23=bank))
        groups = np.arange(4 * 2 * TARGETS * 3, dtype="f").reshape(4, -1, 3)
        wide, raw = nomination_inputs(groups, support, np.array([2, 0, 7]), np.array([0, 2], "i2"))
        np.testing.assert_array_equal(wide[2], [[2, 1, 0], [1, 2, 0]])
        np.testing.assert_array_equal(raw["-W"][0, :, 0], groups[0, [TARGETS, TARGETS + 2], 0])
        np.testing.assert_array_equal(raw["C"][0], groups[2, [0, 2]])
        self.assertNotIn("-B", raw)

    def test_nomination_framing_and_incomplete_message(self):
        stream = BytesIO()
        _write(stream, example=np.array([3, 6], "i4"))
        _write(stream, word=np.array("ok"))
        stream.seek(0)
        np.testing.assert_array_equal(_read(stream)["example"], [3, 6])
        self.assertEqual(_read(stream)["word"].item(), "ok")
        self.assertIsNone(_read(stream))
        with self.assertRaises(EOFError):
            _read(BytesIO(stream.getvalue()[:8]))

    def test_only_identical_tree_padding_is_skipped(self):
        calls = []

        class Tree:
            def predict(self, a, **_):
                calls.append(len(a))
                return a[:, 0]

        x = np.array([[1, 2], [3, 4], [1, 2], [1, 2]], "f")
        model = _Tree(Tree(), 2, 4)
        np.testing.assert_array_equal(model.predict(x), x[:, 0])
        x[-1, 0] += 1
        np.testing.assert_array_equal(model.predict(x), x[:, 0])
        self.assertEqual(calls, [2, 4])

    def test_bad_graph_cache_offsets_rejected_before_cuda(self):
        cache = object.__new__(GraphCache)
        cache.blocks = [[(1, 1)]]
        bad = np.zeros(130, "i4")
        bad[1] = 3
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "cell"
            bad.tofile(p)
            with p.open("rb") as f, self.assertRaisesRegex(ValueError, "offset"):
                list(cache.read(f, 0))

    def test_graph_stream_preserves_reference_crosswalk(self):
        rows = np.arange(13 * 2048, dtype="f").reshape(-1, 2048)
        source = np.array([7, 0, 9, 12])
        ids = np.array([6, 7, 1, 2])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.npy"
            np.save(path, rows)
            [(index, block)] = list(_sequential(path, len(rows), source, ids))
        order = np.argsort(source)
        np.testing.assert_array_equal(index, ids[order])
        np.testing.assert_array_equal(block, rows[source[order]])


if __name__ == "__main__":
    unittest.main()
