"""Synthetic tests of General fit semantics. No private inputs are required."""

import importlib.util
import unittest

import numpy as np

_HAS_DEPS = all(importlib.util.find_spec(m) for m in ("pandas", "scipy"))
_HAS_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(_HAS_DEPS, "requires pandas and SciPy")
class TestGeneralFit(unittest.TestCase):
    def test_gate_gradient_and_bit_layout(self):
        from aigis.phase15.general_fit.gate import features, objective

        x = np.zeros((3, 5, 2), np.uint8)
        x[0, 0, 0] = 1
        x[1, 1, 1] = 16
        x[2] = 7
        a = features(x)
        self.assertAlmostEqual(float(a[0, 7]), 1 / np.sqrt(5), places=6)
        p = np.random.default_rng(80).normal(size=a.shape[1] + 1)
        y = np.array([0.0, 0.0, 1.0])
        w = np.array([0.25, 0.25, 0.5])
        delta = np.random.default_rng(18).normal(size=len(p))
        g = objective(p, a, y, w)[1]
        h = 1.0e-6
        diff = (
            objective(p + h * delta, a, y, w)[0] - objective(p - h * delta, a, y, w)[0]
        )
        self.assertAlmostEqual(float(diff / (2 * h)), float(g @ delta), places=6)

    def test_weak_observations_and_unmeasured_candidates(self):
        import pandas as pd
        from aigis.phase15.general_fit.trees import labels

        frame = pd.DataFrame(dict(q=[0, 0, 1], t=[1, 2, 8], y=[1, 0, 1]))
        z = dict(
            ids=np.array([[1, 2, 3], [9, 7, 6]]), q=frame.q.values, t=frame.t.values
        )
        active, weak = labels(z, frame)
        self.assertEqual(active.tolist(), [[True, False, False], [False, False, False]])
        self.assertEqual(weak.tolist(), [[False, True, False], [False, False, False]])

    def test_balance_and_reverse_contrasts(self):
        import pandas as pd
        from aigis.phase15.general_fit.corrections import pairs

        frame = pd.DataFrame(
            dict(
                q=[0, 0, 0, 1, 1, 2, 2],
                t=[2, 3, 4, 3, 2, 3, 4],
                y=[True, False, False, True, False, True, False],
                pos=np.arange(7),
                source=["N"] * 5 + ["S"] * 2,
                endpoint="A",
                keep_all=True,
                max_all=0.0,
            )
        )
        coords, w, both = pairs(frame, "all")
        np.testing.assert_array_equal(coords, [[0, 1], [0, 2], [3, 4], [5, 6]])
        np.testing.assert_allclose(w, [0.125, 0.125, 0.25, 0.5])
        np.testing.assert_array_equal(both, [True, False, True, False])

    def test_grid_and_selection(self):
        from aigis.phase15.general_fit.policy import grid, statistics, winners

        w = grid(3)
        self.assertEqual(w.shape, (16, 36))
        np.testing.assert_array_equal(w[:8, 4:20], w[:8, 20:36])
        self.assertTrue((w[8:, 1] > 0).all())
        r = np.zeros((16, 1, 5))
        r[[3, 9], 0, 0] = 1.0
        summary = statistics(w, [r, r, r])
        chosen = winners("cb", summary, w)
        self.assertEqual(chosen["aigis_cb"]["proposal"], 9)
        self.assertEqual(chosen["fixed_cb"]["proposal"], 3)

    @unittest.skipUnless(_HAS_TORCH, "requires PyTorch")
    def test_auxiliary_balancing(self):
        import torch
        from aigis.phase15.general_fit.broad import objective, options

        scores = torch.zeros(2, 4)
        labels = torch.tensor([[1.0, 1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
        self.assertAlmostEqual(
            float(objective(scores, labels, "five")), np.log(4), places=6
        )
        self.assertAlmostEqual(
            float(objective(scores, labels, "balanced")), 1.23 * np.log(4), places=6
        )
        self.assertAlmostEqual(
            float(objective(scores, labels, "ppb")), np.log(2), places=6
        )
        self.assertEqual(
            [options(s)["epochs"] for s in ("five", "balanced", "ppb")], [20, 20, 40]
        )


if __name__ == "__main__":
    unittest.main()
