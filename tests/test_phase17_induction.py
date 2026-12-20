import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional Torch")
class Induction(unittest.TestCase):
    def trial(self):
        n = 24
        example = np.arange(n)
        row = np.column_stack((example, example % 2, example % 12, example % 3 == 0))
        q = n + np.arange(4)
        assays = np.column_stack((q, np.arange(4) + 12, [1, 1, 0, 1]))
        return {
            "rows": row,
            "reference": np.arange(28),
            "query": q,
            "recipients": np.arange(12, 24),
            "truth": assays[[0, 1, 3], :2],
            "assays": assays,
        }

    def test_exclusions(self):
        from research.phase17.inductive import read_trial

        with tempfile.TemporaryDirectory() as f:
            for col, val in ((0, 24), (2, 12)):
                ex = self.trial()
                ex["rows"][-1, col] = val
                dest = Path(f) / "bad.npz"
                np.savez(dest, **ex)
                with self.assertRaises(ValueError):
                    read_trial(dest, 24)

    def test_from_scratch(self):
        import torch

        from research.phase17.inductive import (
            Allocation,
            InputBank,
            evaluate,
            read_trial,
            restore,
            settings,
            task,
            train,
        )

        torch.manual_seed(9751)
        nt = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, nt)
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as f:
            root = Path(f)
            np.savez(root / "trial.npz", **self.trial())
            trial = read_trial(root / "trial.npz", 24)
            bank = InputBank(
                torch.randint(0, 256, (28, 5, 256), dtype=torch.uint8),
                torch.randn(28, 2048),
                torch.randn(28, 768),
            )
            descriptors = torch.randn(24, 16).numpy()
            donors, run = task(bank, trial, descriptors, "toy")
            self.assertEqual(list(donors), list(range(12)))
            self.assertFalse(set(run.plan.ids).intersection(trial["query"]))
            config = settings(
                "joint", Allocation.task(1), epochs=2, batch=8, small=True
            )
            result = train(run, config, root)
            fitted, _ = restore(result, descriptors[donors], torch.device("cpu"))
            stats = evaluate(fitted, bank, trial, descriptors, root, chunk=3)
            self.assertEqual(stats["active"]["positive_queries"], 3)
            with np.load(root / "predictions.npz") as p:
                self.assertEqual(p["response"].shape, (4, 10))
                self.assertTrue(np.isin(p["active"], trial["recipients"]).all())
            with self.assertRaises(ValueError):
                restore(result, descriptors[donors][::-1], torch.device("cpu"))
