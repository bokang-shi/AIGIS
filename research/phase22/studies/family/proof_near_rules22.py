"""Synthetic proof of calibration, identity exclusion and grouped policy generation."""

import os
import numpy as np
import locks_near22 as p


def test():
    assert 'F5_REVIEW' not in os.environ
    rng = np.random.default_rng(7121901)
    _, t, _, y, rank = p.N.a.read_rows(p.R.r.INPUT)
    fake = rng.standard_normal((6, 2, 3, p.D.ALL))
    latent = rng.normal(size=p.D.ALL)
    latent[: len(y)] += 2 * y - 1
    fake += latent
    raw = p.margins(fake)
    roles = p.N.assignments(t, rank, p.D.TR)
    cal, checks = p.predict(raw, y, t, roles['outer'])
    assert len(cal) == 10 and len(checks) == 25 and np.isfinite(np.array(list(cal.values()))).all()
    train = roles['outer'][t[: p.TR]]
    for group in range(25):
        inside = np.flatnonzero(train == group)
        test = np.flatnonzero(roles['outer'][t] == group)
        for q in test[[0, -1]]:
            valid = inside[t[inside] != t[q]]
            assert len(valid) <= 775 and (t[valid] != t[q]).all()
            for which in ('mean', 'lower'):
                x = raw['nested_' + which]
                sampled = valid[y[valid] == 0]
                reported = valid[y[valid] == 1]
                non = (1 + np.sum(x[sampled] >= x[q])) / (len(sampled) + 1)
                yes = (1 + np.sum(x[reported] <= x[q])) / (len(reported) + 1)
                assert cal[which + '_tail'][q] == 1.0 - non
                assert cal[which + '_contrast'][q] == yes / (non + yes)
                assert cal[which + '_guarded'][q] <= cal[which + '_logistic'][q]
    anchors, old = p.prior()
    scores = {**anchors, **{k: p.expit(v[p.TR :]) for k, v in raw.items()}, **{k: v[p.TR :] for k, v in cal.items()}}
    rules, mat, sets = p.L.grade_rules(scores, old['frequency'][p.TR :], p.D.validation())
    assert mat.shape == (5340, 7, 30)
    assert np.ptp(mat[:, 1, :].sum(0)) < 1e-6
    assert np.ptp(mat[:, -1, :].sum(0)) < 1e-6
    print('PASS three hundred direct calibration checks across all twenty-five folds, 30 scores, 210 policies.')


if __name__ == '__main__':
    with p.R.S.threadpool_limits(1):
        test()
