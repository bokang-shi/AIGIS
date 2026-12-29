"""Test the masks and original reference banks without opening F5 development outcomes."""

import os
import tempfile
from pathlib import Path
import numpy as np

import reciprocal_train22 as train
import reciprocal_fields22 as f

c, D, T, V, N = f.c, f.D, f.T, f.V, f.N


def gradient():
    rng = np.random.default_rng(8823)
    n = 600
    t = rng.integers(0, 20, n)
    g = rng.integers(0, 20, n)
    y = rng.integers(0, 2, n).astype('d')
    z = rng.normal(size=n)
    for kind in ('rank', 'tail'):
        loss = train.Objective(kind, y, t, g)
        first, h = loss.gradient(z)
        assert h.min() > 0
        for _ in range(8):
            d = rng.normal(size=n)
            step = 2e-6
            num = (loss.value(z + step * d) - loss.value(z - step * d)) / (2 * step)
            plus = loss.gradient(z + step * d)[0]
            minus = loss.gradient(z - step * d)[0]
            second = d @ (plus - minus) / (2 * step)
            np.testing.assert_allclose(num, d @ first, rtol=5e-7, atol=5e-7)
            assert 0 < second <= h @ (d * d) + 1e-6
    print('Smooth loss gradients and diagonal curvature majorants verified', flush=True)


def direct(raw, C, P, q, seen):
    d, t, g, y = raw
    positive, negative = seen[y[seen] > 0], seen[y[seen] == 0]
    affinity = C[np.ix_(d[q], d[positive])] * P[np.ix_(t[q], t[positive])]
    report = affinity.max(1)
    affinity[g[q, None] == g[positive]] = 0
    weak = C[np.ix_(d[q], d[negative])] * P[np.ix_(t[q], t[negative])]
    own = P[np.ix_(t[q], np.unique(t[seen]))].max(1)
    result = np.column_stack((report, affinity.max(1), weak.max(1), own))
    return result.astype('f')


def certification(p, groups):
    raw = D.packet()
    C = 0.54 * D.gram('c0')
    for step in range(1, 5):
        C += 0.115 * D.gram('c' + str(step))
    P = f.h.cfg.prior.kernel()
    a, b = p['first'], p['second']
    held, alloc, files = f.h.originals(p['t'])
    assert len(files) == 70
    for name in ('A', 'B'):
        np.testing.assert_array_equal(alloc[name], p[name])
        np.testing.assert_array_equal(held[name], p[name + '_margins'])
    used = 0
    for i, j in groups:
        proof = f.trace(p, groups, i, j)
        q = groups[i, j][1]
        for row in proof:
            l, k = row['donor_A'], row['donor_B']
            r = groups[l, k][0]
            for selector, role, first, second, u, v in (('left_fit', 'A', i, k, k, i), ('right_fit', 'B', l, j, l, j)):
                bank = np.flatnonzero((a[:T] != first) & (b[:T] != second))
                assert c.vector(bank.astype('i4')) == row[selector]
                point = q[[0, -1]]
                examples = r[[0, -1]]
                combined = np.r_[point, examples]
                direct_values = direct(raw, C, P, combined, bank)
                other = 'B' if role == 'A' else 'A'
                left = f.element(p, point, role, u)[1]
                right = f.element(p, examples, other, v)[1]
                np.testing.assert_array_equal(direct_values, np.vstack((left, right)))
                used += len(combined)
    assert used == 3200
    print(
        'All 400 crossed contexts checked against historical files. Direct support calculations', 4 * used, flush=True
    )


def invariance(p, groups):
    rng = np.random.default_rng(913)
    z = rng.normal(size=(250, 2, 2, 3))
    h = rng.random((250, 2, 4))
    flip = rng.normal(size=250) > 0
    u = f.derive(z, h, flip)
    v = f.derive(z[:, ::-1], h[:, ::-1], flip)
    np.testing.assert_array_equal(u['support'][:, :26], u['shuffled'][:, :26])
    np.testing.assert_array_equal(u['support'][~flip], u['shuffled'][~flip])
    np.testing.assert_array_equal(u['support'][flip, 26:], -u['shuffled'][flip, 26:])
    for k in (*f.UNFIT, 'support', 'shuffled', 'scores'):
        np.testing.assert_allclose(u[k], v[k], atol=1e-12)
    closed = np.zeros(N + V, int)
    for i, j in groups:
        train, q, rows, w, weights, proof = f.context(p, groups, i, j)
        assert 0 < weights.min() and np.isclose(weights.sum(), 1)
        assert len(rows) == proof[0]['calibration_rows']
        assert len(q['mean']) == 16 * len(w)
        closed[w - T] += 1
    assert np.all(closed == 1)
    print('Receiver coverage, role invariance and preserved assignment marginals verified', flush=True)


def recovery(p, groups):
    # A toy response vector exercises training and restart without grading real outcomes.
    toy = dict(p)
    rng = np.random.default_rng(44413)
    toy['y'] = rng.integers(0, 2, T).astype('d')
    design = train.source()
    with tempfile.TemporaryDirectory() as work:
        folder = Path(work)
        c.save(folder / 'design.json', design)
        q, first, receipt = train.cell(toy, groups, 0, 4, design, folder)
        q2, second, record = train.cell(toy, groups, 0, 4, design, folder)
        np.testing.assert_array_equal(q, q2)
        assert receipt == record and set(first) == set(second)
        for name in first:
            np.testing.assert_array_equal(first[name], second[name])
    print('15 fitted-model writes, all nine forecast rules and a clean restart agree', flush=True)


def test():
    assert __debug__ and 'F5_REVIEW' not in os.environ
    gradient()
    p = f.packet()
    groups = f.partitions(p)
    invariance(p, groups)
    certification(p, groups)
    recovery(p, groups)


if __name__ == '__main__':
    with f.shared.train.threadpool_limits(1):
        test()
