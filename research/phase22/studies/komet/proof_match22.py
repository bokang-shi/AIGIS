"""Check data legality, per-observation order, equal learner counts and isolated repeat controls."""

import os
import numpy as np
import margins_km22 as b
import review_km22 as R

s, c = b.control, b.c


def controls():
    pack, prior, values = s.previous()
    arrays = b.earlier(pack)
    roles = c.issuance(arrays)
    assert len(roles) == 36 and len(R.L.EQUAL) == 20
    payload = {}
    for index, role in enumerate(c.BANKS):
        fit, q, info = c.role(arrays, role)
        axes = np.stack([q + 100000 * index + 7000000 * k for k in range(3)])
        payload[role] = (q, axes.astype('d'))
        assert c.vector(fit) == info['training_sha256']
    ordered = b.assemble(payload, pack)
    rows = np.arange(c.SIZE)
    for name in ('A', 'B'):
        for j in range(6):
            role = arrays[name][arrays['protein']]
            label = [
                name + str(k)
                if j == 5
                else ('A' + str(k) + 'B' + str(j) if name == 'A' else 'A' + str(j) + 'B' + str(k))
                for k in range(5)
            ]
            indices = np.array([c.BANKS.index(p) for p in label])
            for seed in range(3):
                expected = rows + 100000 * indices[role] + 7000000 * seed
                np.testing.assert_array_equal(ordered[name][j, seed], expected)
    print('All 989,388 score positions map to the intended six-by-three recipient banks for both directions.')
    for method in ('specific', 'ranking'):
        outputs = s.verified(pack, method)
        for side in ('A', 'B'):
            vals = pack[side + '_margins'][s.OPTIONS.index(method)]
            q, offset, labels = s.features(vals)
            assert len(labels) == 29
            exact = vals.reshape((18, -1))
            np.testing.assert_array_equal(exact.mean(0), vals.mean((0, 1)))
            np.testing.assert_array_equal(exact.mean(0) - exact.std(0), offset)
            np.testing.assert_array_equal(exact.mean(0)[c.TRAIN :], outputs[side + '_' + method + '_mean'])
            assert np.allclose(q[:, 0], offset, atol=1e-6)
    for left, right in R.L.EQUAL:
        assert R.budgets(left) == R.budgets(right)
    assert R.budgets('B_komet_full') == dict(
        direction='B', references=6, base_learners=18, calibrators=27, training_rows_per_calibrator=2560
    )
    assert R.budgets('B_both_full')['base_learners'] == 36
    assert len(R.pairs_for()) == len(set(R.pairs_for()))
    print('All 4,320 single-objective corrections, 20 equal-count pairs and duplicated-offset controls verified.')


if __name__ == '__main__':
    assert 'F5_REVIEW' not in os.environ
    with s.train.threadpool_limits(1):
        controls()
