import importlib.util
import unittest

import numpy as np

has_torch = importlib.util.find_spec("torch") is not None
if has_torch:
    import torch

    from aigis.phase17.protein.source_competition import (
        excess,
        preserve_evidence_opportunities,
    )
from aigis.phase17.protein.disconnected import disconnected_fraction


@unittest.skipUnless(has_torch, "PyTorch required")
class SlotTests(unittest.TestCase):
    def test_competing(self):
        g = torch.tensor([0, 1, 1, 0, 4, 4])
        template = torch.tensor(
            [[5.0, 3.0, 2.0, 8.0, 6.0, 1.0], [3.0, 4.0, 7.0, 2.0, 5.0, 1.0]]
        )
        proposed = -template
        out = preserve_evidence_opportunities(template, proposed, g, 4)
        self.assertEqual(out.tolist(), [[0, 5, 3, 2], [1, 5, 2, 3]])
        torch.testing.assert_close(g[out], g[template.topk(4).indices])
        self.assertTrue(all(len(r.unique()) == 4 for r in out))
        j = preserve_evidence_opportunities(template, template, g, 6)
        torch.testing.assert_close(j, template.argsort(dim=1, descending=True))

    def test_excess(self):
        p = torch.tensor([1.0, 0.5, 0.05, 0.01])
        torch.testing.assert_close(
            excess(-p.log()), torch.tensor([0.0, 0.0, 0.0, np.log(5.0)], dtype=p.dtype)
        )
        with self.assertRaises(ValueError):
            excess(p, 0.0)

    def test_disconnected(self):
        g = [0, 0, 0, 1, 2, 2]
        b = [3, 3, 3, 2, 2, 1]
        f, obs, mu = disconnected_fraction(g, b)
        self.assertEqual(obs, 6.0)
        self.assertAlmostEqual(mu, 3 * 2 * 0.6 * 0.5 + 0.6)
        self.assertAlmostEqual(f, 1.0 - mu / 6)
        self.assertEqual(disconnected_fraction([0, 0], [2, 2]), (0.0, 2.0, 2.0))
        self.assertEqual(disconnected_fraction([2, 2], [2, 2]), (0.0, 0.0, 0.0))
        self.assertEqual(disconnected_fraction([0], [1]), (0.0, 0.0, 0.0))
        with self.assertRaises(ValueError):
            disconnected_fraction([0], [2])
