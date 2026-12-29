"""Exercise every grade path with invented outcomes. No access to application labels."""

import os
import numpy as np
import locks_family22 as L
import review_family22 as v
from importlib import import_module


def test():
    assert 'F5_REVIEW' not in os.environ
    engine = import_module('f5_review')
    rng = np.random.default_rng(411779)
    raw = {key: rng.standard_normal((2, 3, L.data.ALL)) for key in L.l.NAMES}
    anchors = L.anchors()
    scores, fold, sd, start = L.new_scorebook(raw, anchors)
    roster = {**anchors, **scores}
    d, t, g, _ = L.data.packet()
    meta = L.axes(d, t)
    vals = L.data.validation()
    info, decisions, p = L.grade_rules(roster, meta['frequency'][L.TR :], vals)
    card = dict(methods=list(roster), policies=info)
    z = {
        **meta,
        'methods': np.array(list(roster)),
        'scores': np.column_stack(list(roster.values())),
        'decisions': decisions,
        'calibrated_sets': p,
        'oof': np.column_stack(list(fold.values())),
        'grouped': np.array(list(fold)),
        'separate_keys': np.array(list(start)),
        'separate': np.stack(list(start.values()), axis=-1),
    }
    y = rng.integers(0, 2, size=v.N).astype(float)
    d, t = g[-v.N :], t[-v.N :]
    cuts = np.array([info['validation_cutoffs'][k] for k in roster])
    metrics, errors, sizes, flags = engine.get_stats(z['scores'][v.V :], cuts, y, d, t)
    assert len(v.signs(card['methods'], metrics, errors, sizes, flags, v.PAIRS)) == len(v.PAIRS) * 7
    assert len(v.threshold_work(engine, card, z, y)) == 33 * 7
    assert [len(x) for x in v.conformal(card, z, y)] == [33 * 2 * 3, len(v.MAIN) * 2 * 4]
    assert len(v.stratify(engine, card, z, y, d, t)[0]) == len(v.MAIN) * 7
    assert len(v.workload_bootstrap(engine, card, z, y, d, t, draws=49)) == len(v.PAIRS) * 12
    print('PASS 33 methods on invented outcomes, crossed cluster intervals, subgroups and shared product draws')


if __name__ == '__main__':
    test()
