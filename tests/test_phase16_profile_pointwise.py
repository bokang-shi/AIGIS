import unittest

import numpy as np

try:
    import torch
except ModuleNotFoundError as exc:
    raise unittest.SkipTest("Optional PyTorch extension") from exc
from aigis.phase16.profile_ligands import features
from aigis.phase16.profile_pointwise import Pointwise


def test_independent():
    torch.manual_seed(71)
    model = Pointwise().eval()
    x = torch.randn((3, 64, 28))
    prior = torch.randn(3, 64)
    old, _ = model(x, prior)
    x[:, 1:] = 0.0
    prior[:, 1:] = -15.0
    new, _ = model(x, prior)
    torch.testing.assert_close(old[:, 0], new[:, 0])


def test_invisible():
    rng = np.random.default_rng(37)
    y = rng.integers(0, 2, (3, 144, 64))
    present = rng.random((3, 144)) > 0.15
    d = np.full((3, 144), 50.0)
    score = np.ones((3, 144))
    freq = np.ones((3, 64))
    a = features(y, score, d, present, freq)
    y[~present] = 1 - y[~present]
    b = features(y, score, d, present, freq)
    for p, q in zip(a, b):
        np.testing.assert_allclose(p, q)


class TestProfilePointwise(unittest.TestCase):
    test_independent = staticmethod(test_independent)
    test_invisible = staticmethod(test_invisible)
