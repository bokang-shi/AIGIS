import unittest

import numpy as np
from aigis.phase16.profile_carry import correction, uplift


def test_carry_preserves_axes():
    rng = np.random.default_rng(392)
    ids = np.broadcast_to(np.arange(24), (8, 24)).copy()
    ids[:, 23] = -1
    ok = np.ones_like(ids, bool)
    ok[0] = False
    ok[2, 5] = False
    x = rng.normal(size=(*ids.shape, 2))
    shift = uplift(rng.normal(size=ids.shape), rng.normal(size=ids.shape))
    delta = correction(x, ids, shift, ok)
    assert np.all(delta[~ok] == 0.0)
    assert np.all(delta[:, 23] == 0.0)
    scale = np.array([3.0, 0.5])[None, None, :]
    np.testing.assert_allclose(
        correction(x * scale + 23.0, ids, shift, ok), delta * scale, atol=1.0e-12
    )
    np.testing.assert_allclose(correction(x, ids, -shift, ok), -delta)
    np.testing.assert_allclose(correction(x, ids, np.zeros_like(shift), ok), 0.0)


class TestProfileCarry(unittest.TestCase):
    test_carry_preserves_axes = staticmethod(test_carry_preserves_axes)
