"""Train a receptor programme on generated data with one interruption and compare weights."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import torch
except ImportError:
    torch = None
if torch is not None:
    from aigis.phase17.refit import RecordPlan
    from aigis.phase17.rotation import Allocation
    from research.phase17.train_panel import ProgrammeTask, restore, settings, train


class ToyBank:
    def __init__(self, n):
        self.device = torch.device("cpu")
        self.source_sign = torch.ones(n)
        self.data = (
            torch.randint(256, (n, 5, 256), dtype=torch.uint8),
            torch.randn(n, 2048),
            torch.ones(n, dtype=torch.bool),
            torch.randn(n, 768),
            torch.ones(n, dtype=torch.bool),
        )

    def inputs(self, ix):
        return tuple(x[ix] for x in self.data)

    def initialise(self, model, plan, seed):
        pass


@unittest.skipUnless(torch is not None, "Needs torch")
class FitState(unittest.TestCase):
    def test_unknown_held_and_resumed(self):
        torch.manual_seed(18)
        n = 13
        bank = ToyBank(n)
        rows = np.array([[i, k % 2, (i + k) % 6, k] for i in range(n) for k in [0, 1]])
        empty = {"records": np.empty((0, 4), dtype=np.int64), "fold": np.arange(4)}
        plan = RecordPlan(rows, empty, np.array([], dtype="i"), n, 6, extend=False)
        desc = torch.randn(6, 16)
        task = ProgrammeTask(bank, plan, desc, {"restricted_axis": True})
        c = settings("joint", Allocation.task(1), epochs=3, batch=4, small=True)
        with tempfile.TemporaryDirectory() as dest:
            first = Path(dest) / "first"
            resumed = Path(dest) / "resumed"
            path = train(task, c, first)
            pause = train(task, c, resumed, stop_after=1)
            self.assertEqual(pause.name, "resume.pt")
            other = train(task, c, resumed)
            self.assertEqual(other.name, "final.pt")
            direct, m = restore(path, desc.numpy(), "cpu")
            seen, v = restore(other, desc.numpy(), "cpu")
            torch.testing.assert_close(v, m)
            for k, p in direct.state_dict().items():
                torch.testing.assert_close(p, seen.state_dict()[k], atol=0.0, rtol=0.0)
            from aigis.phase17.bound import Bound

            item = torch.load(path, weights_only=True, map_location="cpu")
            candidate = Bound.from_checkpoint(item, desc.numpy(), "cpu", targets=6)
            with torch.inference_mode():
                observed = candidate(*bank.inputs(slice(0, 2)))
                expected = direct(
                    *bank.inputs(slice(0, 2)), descriptors=desc, support=m
                )
                torch.testing.assert_close(observed, expected)
                torch.testing.assert_close(
                    candidate.readouts(*bank.inputs(slice(0, 2)))[0], observed
                )
            with self.assertRaises(ValueError):
                Bound.from_checkpoint(item, desc.numpy()[::-1], "cpu")
            with self.assertRaises(ValueError):
                Bound.from_checkpoint(item, desc.numpy(), "cpu", fold=3)
            other_axis = torch.randn(8, 16)
            scores = seen.score_external(bank.inputs(slice(0, 2)), other_axis)
            self.assertEqual(tuple(scores.shape), (2, 6, 8))
            self.assertTrue(torch.isfinite(scores).all())
            with self.assertRaisesRegex(ValueError, "different|changed"):
                train(task, {**c, "epochs": 4}, resumed)
            with self.assertRaises(ValueError):
                restore(path, desc.flip(0).numpy(), "cpu")
