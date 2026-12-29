"""Array, channel and exclusion invariants for the same-panel molecular holdout."""

import numpy as np
import cold_graph22 as g
from cold_graph22 import r


def test_arms():
    rng = np.random.default_rng(48451)
    x = rng.standard_normal((19, 2, 2, 58)).astype('f')
    assert g.features(x, 'joint').shape == (19, 120)
    for arm in g.ARMS:
        y = g.features(x, arm)
        np.testing.assert_array_equal(y, g.features(x[:, ::-1], arm))
        assert y.shape == (len(x), g.WIDTH[arm]) and np.isfinite(y).all()
    for outcome, arm in ((0, 'reports'), (1, 'sampled')):
        x0 = x.copy()
        x0[:, :, outcome] = 0
        np.testing.assert_array_equal(g.features(x0, arm), g.features(x, arm))
    direct = x[..., :20].reshape(19, 2, 2, 4, 5)
    walk = x[..., 20:].reshape(19, 2, 2, 2, 19)
    copy = x.copy()
    direct[..., [2, 4]] = np.nan
    walk[..., 11:] = np.nan
    for arm in ('chemical', 'receptor', 'marginal', 'direct', 'joint', 'sampled', 'reports'):
        np.testing.assert_array_equal(g.features(copy, arm), g.features(x, arm))
    assert not np.isfinite(g.features(x, 'rewired')).all()


def test_geometry():
    rng = np.random.default_rng(525171)
    chem = np.square(rng.random((17, 17), dtype='f'))
    prot = np.square(rng.random((13, 13), dtype='f'))
    d = rng.integers(0, 17, size=108)
    t = rng.integers(0, 13, size=108)
    bank = np.arange(30)
    q = np.arange(30, len(t))
    z = g.class_profile(chem, prot, d, t, q, bank, rng.permutation(30))
    c = g.class_profile(chem, prot, d[::-1].copy(), t, q, bank, rng.permutation(30))
    assert z.shape == (len(q), 58)
    np.testing.assert_array_equal(z[:, [21, 40]], c[:, [21, 40]])
    h = r.assignment(np.arange(100))
    np.testing.assert_array_equal(r.assignment(np.arange(100)[::-1]), h[::-1])
    assert np.all(np.bincount(h, minlength=5) > 0)


def audit(packet):
    groups = r.groups(packet)
    assert len(groups) == 125
    count = np.zeros(r.c.SIZE, dtype='i4')
    equality = {}
    for role in r.ROLES:
        first, second, q, meta = r.select(packet, role)
        count[q] += 1
        assert len(first) == len(second) == meta['train']
        equality[role] = set(q.tolist())
    assert np.all(count == 32)
    for cell in r.CELLS:
        rows, q, details = r.contexts(packet, groups, cell)
        assert len(details) == 64 and len(rows) > 0 and len(q) > 0
        for left, right, donor in details:
            for v in (left, right):
                assert equality[v].issuperset(q.tolist()) and equality[v].issuperset(donor.tolist())
    return int(count.sum())
