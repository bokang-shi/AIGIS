"""Paired loss, mobility and query independence controls. Synthetic fixtures only."""

import numpy as np
import bridge_views22 as v
import bridge_loss22 as loss


def test_gradient():
    rng = np.random.default_rng(1771)
    y = rng.integers(0, 2, size=41)
    x = rng.normal(size=len(y))
    criterion = loss.Loss(y, np.arange(len(x)) % 6, np.arange(len(x)) % 7)
    for policy in loss.SETTINGS:
        learner = criterion.objective(policy)
        grad, h = learner(x, None)
        for _ in range(4):
            step = 1e-5
            w = rng.normal(size=len(x))
            a, b = x + step * w, x - step * w
            diff = (criterion.evaluate(a, policy) - criterion.evaluate(b, policy)) / (2 * step)
            np.testing.assert_allclose(grad @ w, diff, atol=1e-7)
            value = w @ (learner(a, None)[0] - learner(b, None)[0]) / (2 * step)
            assert 0 < value <= h @ (w * w) + 1e-7


def test_support():
    rng = np.random.default_rng(1394)
    d, t = np.nonzero(rng.random((32, 26)) < 0.2)
    bank = np.flatnonzero((d < 21) & (t < 17))
    test = np.flatnonzero((d >= 21) & (t >= 17))
    z = dict(drug=d, t=t, dc=d, tc=t, y=rng.integers(0, 2, size=len(d)))
    views = {k: rng.random((32, 32), dtype='f') for k in v.NAMES}
    a, proof = v.context(z, views, bank, test, (18331, 0, 0))
    unlabelled = {**z, 'y': 1 - z['y']}
    unlabelled['y'][bank] = z['y'][bank]
    o = rng.permutation(len(test))
    b, control = v.context(unlabelled, views, bank, test[o], (18331, 0, 0))
    assert proof['train_labels'] == control['train_labels']
    np.testing.assert_allclose(a[o], b, atol=1e-6)
    for k in (0, 1):
        for name in v.VARIANTS:
            features = v.design(a[:, k], name)
            if name in ('chemical', 'protein'):
                axis = (d if name == 'chemical' else t)[test]
                for key in np.unique(axis):
                    assert not np.ptp(features[axis == key], axis=0).any()
        direct = v.design(a[:, k], 'all')
        null = v.design(a[:, k], 'late_null')
        assert np.array_equal(direct[:, :24], null[:, :24])


if __name__ == '__main__':
    test_gradient()
    test_support()
    print('Differential, diagonal-bound and intervention checks passed.')
