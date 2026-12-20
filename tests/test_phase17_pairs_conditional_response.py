import unittest
from importlib.util import find_spec

if find_spec("torch") is None:
    raise unittest.SkipTest("Requires torch")
else:
    import numpy as np
    import torch

    from aigis.phase17.pairs.conditional_response import paired_reference


class ConditionalCheck(unittest.TestCase):
    def test_exclusion(self):
        ids = np.array([6, 9, 2, 9, 6, 2, 2, 1])
        opposite = torch.arange(len(ids))
        similarity = torch.randn((len(ids), len(ids)), dtype=torch.double)
        x = torch.arange(len(ids), dtype=torch.double)
        y = paired_reference(ids, opposite, similarity, x)
        for j in range(len(ids)):
            others = np.flatnonzero((ids == ids[j]) & (np.arange(len(ids)) != j))
            if len(others):
                a = x[others].mean()
                torch.testing.assert_close(y["average"][j], a)
                q = x.clone()
                q[j] += 32.0
                v = paired_reference(ids, opposite, similarity, q)
                torch.testing.assert_close(y["tilt1"][j], v["tilt1"][j])
            else:
                self.assertEqual(y["average"][j].item(), 0.0)
                self.assertEqual(y["tilt1"][j].item(), 0.0)


if __name__ == "__main__":
    unittest.main()
