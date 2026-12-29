"""Exercise all linked statistics on synthetic paired observations with tied scores."""

import os
from importlib import import_module
import numpy as np
import review_transfer22 as R

P = R.policy
N, V = R.N, R.V


def run():
    assert __debug__ and 'F5_REVIEW' not in os.environ
    engine = import_module('f5_review')
    rng = np.random.default_rng(291387)
    y = (np.arange(N) % 2).astype('d')
    t = (np.arange(N) // 2) % 422
    d = (np.arange(N) // 2) % 770
    group = np.r_[rng.integers(0, 422, size=V), t]
    n = N + V
    signs = rng.integers(-1, 2, size=(422, len(R.SCHEMES)))[group]
    tie = rng.uniform(size=422)[group] < 0.5
    baseline = rng.uniform(size=422)[group]
    training = rng.integers(0, 2, size=V).astype('d')
    methods = {}
    for arm in R.ARMS:
        x = rng.integers(0, 45, size=(2, n)).astype('d')
        x += 11 * np.r_[training, y]
        tab = P.choose(tie, signs, *x)
        for k, v in tab.items():
            methods[arm + '--' + k] = v
    scores = np.column_stack(list(methods.values()))
    card = dict(methods=list(methods))
    values = dict(scores=scores, signs=signs, fallback=tie, means=baseline, **P.decisions(scores, training))
    data = R.assessment(card, values, y, d, t, engine)
    R.original.DRAWS = 2048
    data['randomisation'] = R.shuffle(card, values, y, t, data['effects'], replay=False)
    for key, table in data.items():
        assert all(tuple(r) == tuple(table[0]) for r in table)
        print(key, len(table))
    assert len(data['metrics']) == 144 and len(data['randomisation']) == 108
    print('Paired changes, interactions, empirical assignment checks, repeated ties and opportunity budgets passed.')


if __name__ == '__main__':
    with P.prior.study.train.threadpool_limits(1):
        run()
