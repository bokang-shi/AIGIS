"""Ensure the paired collision gate and all class-specific fields hold."""

import numpy as np
from swap_fields22 import field, e, q


def test_moves():
    # same-class duplicate, one connectivity conflict, and free vertices
    d = np.arange(180)
    g = d.copy()
    g[2] = g[1]
    g[7] = g[6]
    t = (d * 47) % 12
    t[2] = t[1]
    t[7] = t[6]
    y = d % 2
    y[1:3] = 0
    p = dict(d=d, g=g, t=t, y=y)
    bank = np.arange(len(d))
    selected = q.conflicts(p, bank)
    np.testing.assert_array_equal(np.flatnonzero(selected), [6, 7])
    moves, evidence = q.audit(p, bank, (0, 2))
    assert len(moves) == len(q.SEEDS) == 3
    for m, h in zip(moves, evidence['runs'], strict=True):
        assert h['plan']['frozen_slots'] == 4 and h['plan']['conflicts'] == 1
        for k, r in enumerate(m):
            assert h['gates'][k]['accepted'] > 0
            assert h['trace'][-2 + k]['changed_unique'] > 0
            assert sorted(r.tolist()) == list(range(len(r)))
    plane = dict(p)
    plane['t'] = np.zeros_like(t)
    plane['g'] = d.copy()
    perm, flat = q.sample(plane, bank, (0, 2), q.SEEDS[0])
    assert sum(r['accepted'] for r in flat['gates']) == 0
    for r in perm:
        np.testing.assert_array_equal(r, np.arange(len(r)))


def test_fields():
    rng = np.random.default_rng(45501)
    chem = rng.random((61, 61), dtype='f')
    prot = rng.random((19, 19), dtype='f')
    d = rng.integers(0, len(chem), size=330)
    t = rng.integers(0, len(prot), size=330)
    p = dict(d=d, g=d, t=t)
    rows = np.arange(108)
    trial = np.arange(108, 330)
    order = np.arange(108)
    direct = np.zeros((len(trial), *e.SHAPE[1:]), 'f')
    field(p, chem, prot, trial, rows, order, direct)
    expected = e.block(p, chem, prot, trial, rows, order)[0]
    np.testing.assert_array_equal(direct, expected)
