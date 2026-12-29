"""Dense small-matrix gradient proof, omission audit and exact residual reload checks."""

import os
import tempfile
from pathlib import Path
import numpy as np

import rank_train22 as runner
import rank_loss22 as loss

cfg = runner.cfg


def dense(scores, y, f):
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    x, z = scores[pos], scores[neg]
    quota = f * len(neg)
    value = np.sort(z)[-int(np.ceil(quota))]
    w = (z > value).astype(float) + (z == value) * (quota - np.sum(z > value)) / np.sum(z == value)
    assert np.isclose(w.sum(), quota)
    mass = w * len(y) / (len(x) * quota)
    margin = (1 + z[None, :]) - x[:, None]
    penalty = 0.5 * (mass * np.maximum(0.0, margin) ** 2).sum()
    g = np.zeros(len(y))
    h = np.zeros(len(y))
    dw = mass * np.maximum(0.0, margin)
    dd = mass * (margin > 0)
    g[pos] = -dw.sum(1)
    g[neg] = dw.sum(0)
    h[pos] = dd.sum(1)
    h[neg] = dd.sum(0)
    return penalty, g, h


def mathematical():
    rng = np.random.default_rng(81431)
    for n in (16, 59, 220, 709):
        y = rng.integers(0, 2, n)
        x = rng.normal(size=n)
        for q in (x, np.round(x, 1), np.zeros(n), np.round(x)):
            for f in (0.05, 0.20, 0.375, 1.0):
                _, a, b = dense(q, y, f)
                g, h = loss.penalty(q, y, f)
                np.testing.assert_allclose(g, a, atol=5e-10, rtol=0)
                np.testing.assert_allclose(h, b, atol=5e-10, rtol=0)
        step = 1e-6
        for j in (0, 1, 2):
            v = np.zeros(n)
            v[j] = step
            g, h = loss.penalty(x, y, 0.1)
            high, q1, _ = dense(x + v, y, 0.1)
            low, q2, _ = dense(x - v, y, 0.1)
            assert abs((high - low) / (2 * step) - g[j]) < 1e-6
            assert abs((q1[j] - q2[j]) / (2 * step) - h[j]) < 1e-6
    print('Passed 64 dense gradient and curvature comparisons plus twelve finite differences')


def assignment():
    root = Path(os.environ['F5_FAMILY'])
    _, roles = runner.parent(root / 'nearA')
    raw = cfg.prior.read_rows(root / 'materialsA')[:4]
    check = np.zeros(cfg.ALL, 'i4')
    for i in range(runner.OUTER):
        fit, apply = runner.references(raw, roles, i)
        hits = np.zeros(cfg.TR, 'i4')
        for j in range(runner.BANKS):
            original = runner.near.rows(raw, roles, i, j + 1)
            inner = fit[roles['inner'][i, raw[1][fit]] == j]
            rr = runner.append(original, inner, raw)
            assert len(inner) == 3720 and len(original[3]) == 14880
            assert not np.intersect1d(raw[1][inner], raw[1][original[-1]]).size
            np.testing.assert_array_equal(rr[-1][14880 : 14880 + len(apply)], apply)
            hits[inner] += 1
        check[apply] += 1
        assert (hits[fit] == 1).all() and hits.sum() == 18600
    assert (check == 1).all()
    print('Verified all 125 omitted training panels and assessment-receptor isolation')


def simulated():
    rng = np.random.default_rng(3241)
    runner.THREADS = 2
    n, q = 3800, 91
    a = np.arange(n)
    b = np.arange(n, n + q)
    d = rng.integers(240, size=n + q)
    t = np.r_[rng.integers(70, size=n), rng.integers(70, 110, q)]
    x = rng.standard_normal((n + q, 82)).astype('f')
    y = (x[:n, 1] + rng.standard_normal(n) > 0).astype('f')
    raw = (d, t, d, y)
    protein = rng.uniform(size=(110, 110)).astype('f')
    m = rng.normal(size=(2, 3, q))
    future, names = runner.details(x[n:], runner.columns(), m, t[:n], t[n:], protein)
    assert len(names) == 95
    payload = (rng.normal(size=(n, len(names))).astype('f'), np.stack([future] * 5), names, a, b, 'synthetic')
    with tempfile.TemporaryDirectory() as f:
        scores, record = runner.stage(raw, payload, Path(f), 0, steps=16)
        replica, stamp = runner.stage(raw, payload, Path(f), 0, steps=16)
        np.testing.assert_array_equal(scores, replica)
        assert scores.shape == (5, 3, 5, q) and len(record['models']) == 15 and stamp == record
        for j in range(1, 5):
            np.testing.assert_array_equal(scores[:, :, 0], scores[:, :, j])
    print('All 15 boosters, replicated input orders and restart verified')


if __name__ == '__main__':
    assert 'F5_REVIEW' not in os.environ
    mathematical()
    assignment()
    simulated()
