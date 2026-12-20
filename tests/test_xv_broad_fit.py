"""Synthetic tests for the frozen Broad recipe. No private data, GPU or refit required."""

import json
from importlib.util import find_spec
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np


SCIPY = find_spec("scipy") is not None
TORCH = SCIPY and find_spec("torch") is not None
if SCIPY:
    from scipy.sparse import csr_matrix

    from aigis.phase15.broad_fit import _inputs as inputs, _state, _trees
    from aigis.phase15.broad_fit.__main__ import model_path, selection
if TORCH:
    import torch

    from aigis.phase15.broad_fit import _heads, _lists


@unittest.skipUnless(SCIPY, "The Broad feature loader uses scipy")
class ArchiveContract(unittest.TestCase):
    def test_recipe_and_member_selection(self):
        with TemporaryDirectory() as tmp:
            target = inputs.folder(tmp) / "frozen.json"
            target.parent.mkdir(parents=True)
            data = {
                key: sorted(items) for key, items in inputs.expected_members().items()
            }
            data.update(cache="v2", era="all", fields=list(map(str, range(203))))
            target.write_text(json.dumps(data), encoding="utf-8")
            lock = inputs.read_lock(tmp)
            group = selection(lock, "all", ["lgraph_8641_24", "wide_7105"])
            self.assertEqual(
                group, {"lists": ["lgraph_8641_24"], "heads": ["wide_7105"]}
            )
            with self.assertRaises(ValueError):
                selection(lock, "trees", ["wide_7105"])
            data["sets"][data["sets"].index("lgraph_8641_24")] = "lgraph_8641_32"
            target.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(ValueError):
                inputs.read_lock(tmp)

    def test_training_inputs_and_destinations(self):
        root = Path("data")
        files = set(inputs.inventory(root))
        self.assertEqual(len(files), 155)
        self.assertIn(inputs.folder(root) / "early" / "links.npz", files)
        self.assertNotIn(inputs.folder(root) / "all" / "links.npz", files)
        self.assertEqual({p.name for p in files if "ppb36" in p.parts}, {"axes.tsv"})
        for kind, stems in inputs.expected_members().items():
            group = {"nets": "heads", "models": "trees", "sets": "lists"}[kind]
            for stem in stems:
                out = model_path(root, group, stem, "all")
                self.assertNotIn(out, files)
                self.assertIn(stem, str(out))

    def test_labels_precede_candidate_truncation(self):
        truth = csr_matrix([[1, 0, 1, 0, 1], [0, 1, 0, 0, 0]])
        y, count = inputs.labels(truth, np.array([[2, 0], [4, 3]]))
        np.testing.assert_array_equal(y, [[1, 1], [0, 0]])
        np.testing.assert_array_equal(count, [3, 1])
        w = _trees.row_weights(count, 1.0)
        np.testing.assert_allclose(w, [0.5, 1.5])

    def test_study_rows_must_match_primary_candidates(self):
        with TemporaryDirectory() as root:
            w = inputs.folder(root)
            for name in ("grow/fields", "support/grow"):
                (w / name).mkdir(parents=True)
            ids = np.arange(24, dtype=np.int16)[None, :]
            x = np.ones((1, 24, 1), np.float32)
            lock = {"nets": ["A"], "fields": ["B"]}
            np.savez(w / "grow/fields/000000.npz", x=x, ix=ids, names=["B"], keys=["A"])
            np.savez(w / "support/grow/000000.npz", x=x, ix=ids[:, ::-1], names=["C"])
            with self.assertRaisesRegex(ValueError, "Misaligned"):
                next(inputs.blocks(root, lock, True, True, 1))

    def test_existing_final_cannot_be_replaced(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "final"
            _state.destination(p, lambda f: f.write_bytes(b"first"))
            with self.assertRaises(FileExistsError):
                _state.destination(p, lambda f: f.write_bytes(b"second"))
            self.assertEqual(p.read_bytes(), b"first")


@unittest.skipUnless(TORCH, "Neural Broad training uses torch and scipy")
class NeuralRecipe(unittest.TestCase):
    def test_original_bit_layout_including_partial_last_block(self):
        raw = np.arange(32 * 5 * 256, dtype=np.int64).astype("u1").reshape(32, 5, 256)
        raw[:, 0, 0] = np.arange(32)
        packed = raw.view(np.uint64).reshape(2, 16, 5, 32).transpose(2, 0, 3, 1)
        np.testing.assert_array_equal(_heads.unpack(packed, 16, 23), raw[16:23])

    def test_measured_coordinates_and_masked_response_loss(self):
        i = torch.tensor([1, 0])
        pos = _heads.coords((torch.tensor([0, 1, 3]), torch.tensor([0, 0, 2])), i)
        weak = _heads.coords((torch.tensor([0, 1, 1]), torch.tensor([1])), i)
        self.assertEqual([v.tolist() for v in pos], [[0, 0, 1], [0, 2, 0], [2, 1]])
        self.assertEqual([v.tolist() for v in weak], [[1], [1], [0, 1]])
        # Isolate the conditional term from the all-target retrieval score.
        stub = SimpleNamespace(score=lambda z: z[:, 0])
        z = torch.zeros((2, 3, 3), requires_grad=True)
        with patch.dict(sys.modules, {"aigis.phase15._stack.broadmodel": stub}):
            value = _heads.loss(
                z, _heads.configuration("competitive"), pos, weak, torch.ones(3)
            )
        value.backward()
        self.assertEqual(z.grad[0, 2, 1].item(), 0.0)
        self.assertEqual(z.grad[1, 2, 2].item(), 0.0)
        self.assertGreater(z.grad[1, 2, 1].item(), 0.0)
        self.assertLess(z.grad[1, 2, 0].item(), 0.0)

    def test_list_scaling_and_preference(self):
        data = np.ones((4, 2, 3), "f")
        _, span, mean, std = _lists.scale_parameters(data, "cpu")
        torch.testing.assert_close(span, torch.ones(3))
        torch.testing.assert_close(mean, torch.zeros(3))
        torch.testing.assert_close(std, torch.full((3,), 0.3))
        p = _lists.configuration("lhot")
        s = torch.tensor([[1.0, -1.0]])
        y = torch.tensor([[1, 0]])
        count = torch.tensor([1])
        self.assertLess(_lists.cost(p, s, y, count), _lists.cost(p, -s, y, count))
        self.assertEqual(_lists.configuration("lgraph")["epoch"], 32)

    def test_resume_restores_optimizer_and_random_stream(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "example.pt"
            model = torch.nn.Linear(2, 1)
            opt = torch.optim.AdamW(model.parameters(), lr=0.01)
            sch = torch.optim.lr_scheduler.StepLR(opt, 1)
            model(torch.ones(2)).sum().backward()
            opt.step()
            sch.step()
            history = [dict(epoch=1, loss=0.5)]
            dev = torch.device("cpu")
            cfg = dict(variant="tiny")
            _state.progress_state(p, cfg, 12, model, opt, sch, dev, history)
            expected = torch.rand(3)
            old = model.weight.clone()
            opt.step()
            epoch, records = _state.resume_state(p, cfg, 12, model, opt, sch, dev)
            self.assertEqual((epoch, records), (1, history))
            torch.testing.assert_close(model.weight, old)
            torch.testing.assert_close(torch.rand(3), expected)
            self.assertEqual(sch.last_epoch, 1)
            self.assertEqual(opt.state[model.weight]["step"].item(), 1)


if __name__ == "__main__":
    unittest.main()
