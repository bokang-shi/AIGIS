"""Small, synthetic, full-path checks for split roles, fitting and resumption."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from aigis.phase17.rotation import Allocation, check_groups, verify_panel

try:
    import torch

    from aigis.phase17.refit import RecordPlan, fit
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None


def panel():
    rng = np.random.default_rng(685)
    k = 24
    i = np.arange(k)
    return {
        "fold": i % 4,
        "group": i,
        "records": np.column_stack([i, i // 2 % 2, i % 12, i // 3 % 2]),
        "packed": rng.integers(0, 256, (k, 5, 256), dtype=np.uint8),
        "graph": rng.normal(size=(k, 2048)).astype("f"),
        "language": rng.normal(size=(k, 768)).astype("f"),
        "eligible": np.ones(12, dtype=bool),
    }


class TestAllocation(unittest.TestCase):
    def test_roles(self):
        z = panel()
        jobs = [Allocation.task(i) for i in range(1, 49)]
        self.assertEqual(len({j.name for j in jobs}), 48)
        for j in jobs:
            source, stack, held = j.roles(z["fold"])
            np.testing.assert_array_equal(
                np.sort(np.r_[source, stack, held]), np.arange(24)
            )
            self.assertEqual([len(source), len(stack), len(held)], [12, 6, 6])
        with self.assertRaises(IndexError):
            Allocation.task(0)
        with self.assertRaises(ValueError):
            check_groups(z["fold"], {"conflict": np.ones(24)})
        verify_panel(z, 12)
        z["records"][1] = z["records"][0]
        with self.assertRaises(ValueError):
            verify_panel(z, 12)

    @unittest.skipIf(torch is None, "Optional PyTorch extension")
    def test_coverage_and_replay(self):
        z = panel()
        u = np.arange(109)
        y = np.column_stack([u, u % 2, u % 12, u % 3 > 0])
        train, stack, held = Allocation.task(1).roles(z["fold"])
        for extend in [True, False]:
            plan = RecordPlan(y, z, train, len(y), 12, extend)
            order = plan.order("adapt" if extend else "replay", 6, {"replay_factor": 7})
            self.assertEqual(len(plan.ids), len(y) + (12 if extend else 0))
            self.assertEqual(len(order), 96)
            self.assertFalse(np.isin(order, len(y) + np.r_[stack, held]).any())
            seen = []
            for i, obs in plan.batches(order, torch.device("cpu"), 19):
                self.assertGreater(len(i), 1)
                actual = plan.records[plan.start[i.numpy()[obs[:, 0].numpy()]]]
                np.testing.assert_array_equal(obs[:, 1:].numpy(), actual[:, [2, 1, 3]])
                seen.extend(i.tolist())
            np.testing.assert_array_equal(seen, order)


@unittest.skipIf(torch is None, "Optional PyTorch extension")
class TestRefit(unittest.TestCase):
    def test_resume(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        import aigis.phase17.refit as training

        example = panel()
        x = torch.from_numpy(example["packed"]).repeat(2, 1, 1)
        g = torch.from_numpy(example["graph"]).repeat(2, 1)
        l = torch.from_numpy(example["language"]).repeat(2, 1)
        ok = torch.ones(48, dtype=torch.bool)
        bank = SimpleNamespace(
            device=torch.device("cpu"),
            panel=example,
            base=24,
            targets=12,
            source=example["records"].copy(),
            source_sign=-torch.ones(48),
            tag={"synthetic": True},
            inputs=lambda i: (x[i], g[i], ok[i], l[i], ok[i]),
            initialise=lambda net, plan, seed: None,
        )
        settings = {
            "token": 24,
            "heads": 4,
            "epochs": 3,
            "depth": 1,
            "width": 48,
            "graph": 32,
            "latent": 28,
            "batch": 12,
        }
        job = Allocation.task(1)

        def check(path):
            return torch.load(path, map_location="cpu", weights_only=True)

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            first = fit(bank, job, root / "ordinary", override=settings)
            write = training.checkpoint

            def interrupted(path, state, minimum=0):
                write(path, state, minimum)
                raise RuntimeError("simulated interruption")

            with (
                patch.object(training, "checkpoint", interrupted),
                self.assertRaisesRegex(RuntimeError, "simulated"),
            ):
                fit(bank, job, root / "restart", override=settings)
            second = fit(bank, job, root / "restart", override=settings)
            self.assertEqual(
                fit(bank, job, root / "restart", override=settings), second
            )
            expected, actual = check(first), check(second)
            self.assertEqual(actual["manifest"], expected["manifest"])
            for k, v in actual["state"].items():
                torch.testing.assert_close(v, expected["state"][k], rtol=0.0, atol=0.0)
            with self.assertRaises(ValueError):
                fit(bank, job, root / "restart", override={**settings, "depth": 2})
