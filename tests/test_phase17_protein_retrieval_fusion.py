import importlib.util
import unittest

has_torch = importlib.util.find_spec("torch") is not None
if has_torch:
    import torch
import numpy as np

from aigis.phase17.protein.domain_mean import unobserved_domain_mean

if has_torch:
    from aigis.phase17.protein.retrieval_fusion import messages, prior_order, select


@unittest.skipUnless(has_torch, "PyTorch required")
class OpportunityTests(unittest.TestCase):
    def test_same_slot(self):
        g = torch.tensor([2, 0, 0, 1, 1])
        v = torch.tensor([[4.0, 3.0, 2.0, 1.0, 1.1]])
        s = torch.tensor([[0.0, 0.0, 3.0, 0.0, 0.0]])
        rule = prior_order(v, v)
        ids = select(rule, v, g, s, k=3)
        self.assertEqual(ids.tolist(), [[0, 2, 1]])
        quota, local = messages(rule, v, g, s)
        torch.testing.assert_close(g[ids], g[quota.topk(3).indices])
        self.assertEqual(local.argmax().item(), 2)
        # Supported-only evidence can change the local order but no allocation slot.
        ss = s.clone()
        ss[0, 0] = 10.0
        torch.testing.assert_close(messages(rule, v, g, ss)[0], quota)

    def test_unsupported_domains(self):
        m = [[1, 0], [1, 1], [1, 0], [0, 1], [0, 1]]
        g = [0, 0, 2, 1, 1]
        a = unobserved_domain_mean(m, g)
        np.testing.assert_array_equal(a.toarray(), np.eye(5)[[1, 0, 2, 4, 3]])
        z = unobserved_domain_mean(m, [0, 0, 2, 1, 0])
        np.testing.assert_allclose(z.toarray().sum(1), 1.0)
        self.assertEqual(z[3, 3], 1.0)
