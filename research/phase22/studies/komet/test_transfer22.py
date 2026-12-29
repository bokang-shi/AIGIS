"""Preflight transfer choices from approved feature inputs with artificial scores only."""

import os
import numpy as np
import lock_transfer22 as L


def exercise():
    assert 'F5_REVIEW' not in os.environ
    pack = L.h.load()
    observed = L.prior.bridge.earlier(pack)
    position = L.selectors(pack, observed)
    t = pack['t'][L.TR :]
    for owner in np.unique(t):
        assert len(np.unique(position['means'][t == owner])) == 1
        assert np.ptp(position['signs'][t == owner], axis=0).max() == 0
        assert np.ptp(position['fallback'][t == owner].astype(int)) == 0
    for k, cohort in enumerate(L.SCHEMES):
        s = position['signs'][L.V :, k]
        owners = t[L.V :]
        print(cohort, 'A,B,tie', *[len(np.unique(owners[s == v])) for v in (1, -1, 0)])
    rng = np.random.default_rng(493876)
    fake = rng.integers(-20, 21, size=(2, L.N + L.V)).astype('d')
    toy_truth = rng.integers(0, 2, size=L.V).astype('d')
    routes = L.choose(position['fallback'], position['signs'], *fake)
    scores = np.column_stack(list(routes.values()))
    result = L.decisions(scores, toy_truth)
    assert np.all((result['weights'][:, 0] <= result['weights'][:, 1]))
    for k, x in enumerate(scores[L.V :].T):
        for i, cost in enumerate(L.COSTS):
            selected = result['weights'][k, i]
            assert abs(selected.sum() - cost) < 1e-9
            assert x[selected > 0].min() >= x[selected < 1].max()
    print('All fixed opportunity controls, ties and one-assignment-per-receptor assertions passed.')


if __name__ == '__main__':
    with L.prior.study.train.threadpool_limits(1):
        exercise()
