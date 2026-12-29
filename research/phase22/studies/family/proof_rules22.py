"""Exercise all decision and calibration paths using invented scores, validation labels and the historical score lock."""

import os
import numpy as np
import locks_family22 as l


def run():
    assert 'F5_REVIEW' not in os.environ
    simple = np.array([0.8, 0.8, 0.9, 0.7, 0.5, 0.2])
    np.testing.assert_array_equal(l.calls(simple, 2), [0.5, 0.5, 1, 0, 0, 0])
    assert l.calls(simple, 0).sum() == 0 and l.calls(simple, 6).sum() == 6
    y = np.array([0, 0, 1, 1, 1, 1])
    p = l.conformal(simple, y, np.array([0.8, 0.95, 0.2]))
    np.testing.assert_allclose(p, [[1.0, 0.8], [1 / 3, 1.0], [1.0, 0.4]])
    assert l.conformal(simple, np.ones(6), simple)[:, 0].min() == 1.0
    assert l.conformal(simple, np.zeros(6), simple)[:, 1].min() == 1.0
    rng = np.random.default_rng(411779)
    raw = {key: rng.standard_normal((2, 3, l.data.ALL)) for key in l.l.NAMES}
    anchors = l.anchors()
    scores, fold, sd, start = l.new_scorebook(raw, anchors)
    values = {**anchors, **scores}
    assert len(fold) == 25 and len(values) == 33 and len(sd) == len(start) == 9
    d, t, _, _ = l.data.packet()
    meta = l.axes(d, t)
    v = l.data.validation()
    info, decisions, p = l.grade_rules(values, meta['frequency'][l.TR :], v)
    assert np.allclose(decisions[:, 1, :].sum(axis=0), [1629] * len(values))
    assert np.allclose(decisions[:, -1, :].sum(axis=0), [1629] * len(values))
    z = list(values).index(l.CHOICE)
    q = values[l.CHOICE]
    for j in range(50):
        rows = meta['frequency'][l.TR : l.TR + l.VA] == meta['frequency'][l.TR + l.VA + j]
        for mode, group in enumerate([np.ones(l.VA, bool), rows]):
            x = q[: l.VA][group]
            y0 = v[group]
            positive = q[l.VA + j]
            p0 = (1 + ((x >= positive) & (y0 == 0)).sum()) / (1 + (y0 == 0).sum())
            p1 = (1 + ((x <= positive) & (y0 == 1)).sum()) / (1 + (y0 == 1).sum())
            np.testing.assert_array_equal(p[mode, j, :, z], [p0, p1])
    print('PASS 33 scoring procedures, decomposed variance, 231 decision paths, 100 direct p-value checks and ties')
    print(info['work'], info['relative_to_Komet'])


if __name__ == '__main__':
    run()
