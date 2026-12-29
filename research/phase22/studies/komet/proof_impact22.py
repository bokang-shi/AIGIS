"""Compare weighted tie handling and the order/volume identity against explicit miniature lists."""

import numpy as np
import bank_impact22 as ins

rng = np.random.default_rng(123751)
for i in range(200):
    m = 32
    x = rng.integers(-3, 5, size=m)
    y = rng.integers(2, size=m).astype('d')
    w = rng.integers(0, 4, size=m).astype('d')
    a = ins.S.Order(x)
    mass = w.sum()
    count = a.cumulative(w[None, :])
    hit = a.cumulative((w * y)[None, :])
    limit = int(rng.integers(1, mass + 1))
    outcome = ins.prefix_counts(count, hit, np.array([limit]), np.array([mass]), np.array([w @ y]))[0]
    left = limit
    actual = 0.0
    for block in sorted(set(x), reverse=True):
        records = x == block
        width = w[records].sum()
        if width:
            used = min(width, left)
            actual += used * (w[records] @ y[records]) / width
            left -= used
        if not left:
            break
    np.testing.assert_allclose(
        outcome,
        [
            actual / limit,
            actual / (w @ y),
            ins.N * actual / mass,
            ins.N * (limit - actual) / mass,
            ins.N * limit / mass,
        ],
        atol=1.0e-9,
    )
    q = np.vstack([outcome, outcome])
    np.testing.assert_allclose(ins.exact(q, q, q, q), 0.0)
    b = q.copy()
    b[:, 0] += 0.05
    np.testing.assert_allclose(ins.exact(b, q, b, q)[:, 1, 0], 0.05)
    np.testing.assert_allclose(ins.exact(b, q, q, b)[:, 2, 0], 0.05)
print('200 weighted complete-tie examples, identity, pure ordering and pure volume checks passed.')
