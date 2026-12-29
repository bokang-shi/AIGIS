"""Seal the reciprocal F5 decisions independently of any matched or assisted intervention."""

from pathlib import Path
import os
import numpy as np
import reciprocal_train22 as train
import reciprocal_common22 as shared

T, V, N, c, D = train.T, train.V, train.N, train.c, train.D
a = train.f.shared
S = shared.S
ROOT = train.ROOT
LOCATION = ROOT / 'locked'
ANCHORS = ('Komet', 'H_B_cautious', 'B_both_full', 'B_both_half', 'A_both_full', 'A_both_half')
PRIMARY = ('support', 'scores')


def comparisons():
    rows = [
        ('support', 'scores'),
        ('support', 'shuffled'),
        ('rank', 'support'),
        ('tail', 'support'),
        ('scores', 'cautious'),
        ('support', 'cautious'),
        ('ensemble', 'support'),
        ('lower', 'support'),
    ]
    for baseline in ('Komet', 'B_both_full', 'A_both_full', 'H_B_cautious'):
        for method in train.f.UNFIT + train.f.ARMS + train.f.COMBINED:
            rows.append((method, baseline))
    assert len(rows) == len(set(rows)) and PRIMARY in rows
    return rows


def issue():
    new = train.verified()
    pack, original, prior = a.previous()
    scores = {k: prior['scores'][:, original['methods'].index(k)] for k in ANCHORS}
    scores.update(new)
    assert len(scores) == 15
    labels = D.validation()
    matrix = np.column_stack(list(scores.values()))
    cut = np.array([shared.policy(x, labels) for x in matrix.T])
    flags = (matrix >= cut[None, :]).T
    alpha, beta, calls, kept = map(np.stack, zip(*(shared.coverage(x, u) for x, u in zip(matrix.T, cut, strict=True))))
    weights = np.stack([[S.L.calls(x[V:], w) for w in shared.COSTS] for x in matrix.T])
    np.testing.assert_allclose(weights.sum(2), np.tile(shared.COSTS, (len(scores), 1)), atol=1e-10, rtol=0)
    for index, k in enumerate(ANCHORS):
        j = original['methods'].index(k)
        np.testing.assert_array_equal(flags[index, V:], prior['decisions'][:, 0, j])
        np.testing.assert_array_equal(weights[index, 0], prior['decisions'][:, 1, j])
    arrays = dict(
        scores=matrix, cut=cut, flags=flags, threshold=alpha, level=beta, calls=calls, retained=kept, weights=weights
    )
    classes = {
        k: ('historical_Komet' if k == 'Komet' else ('prior_AIGIS' if k in ANCHORS else 'AIGIS_only')) for k in scores
    }
    receipt = dict(
        source=train.source(),
        algorithm=c.digest(Path(__file__)),
        estimates=c.digest(ROOT / 'receipt.json'),
        base=c.digest(a.old.FOLDER / 'lock.json'),
        policy=c.digest(c.HERE / 'reciprocal_common22.py'),
        confidence=c.digest(c.HERE / 'COVERAGE.md'),
        names=list(scores),
        identity=classes,
        primary=list(PRIMARY),
        pairs=[list(x) for x in comparisons()],
        training=T,
        validation=V,
        application=N,
        labels=c.vector(labels),
        reviewed=False,
        budgets=list(shared.COSTS),
        coverage=list(shared.COVERAGE),
        scores={k: c.vector(x) for k, x in scores.items()},
        vectors={k: c.vector(v) for k, v in arrays.items()},
    )
    return receipt, arrays


def lock():
    assert __debug__ and not LOCATION.exists() and 'F5_REVIEW' not in os.environ
    receipt, arrays = issue()
    LOCATION.mkdir(exist_ok=False)
    a.h.cfg.save(LOCATION / 'scores.npz', arrays)
    a.h.cfg.save(LOCATION / 'lock.json', {**receipt, 'out': c.digest(LOCATION / 'scores.npz')})
    print(
        'Closed',
        len(receipt['names']),
        'scores',
        len(receipt['pairs']),
        'comparisons',
        c.digest(LOCATION / 'lock.json'),
    )


def check(pin):
    assert __debug__ and pin == c.digest(LOCATION / 'lock.json')
    card = c.read(LOCATION / 'lock.json')
    assert card['out'] == c.digest(LOCATION / 'scores.npz') and not card['reviewed']
    expected, arr = issue()
    assert {**expected, 'out': card['out']} == card
    with np.load(LOCATION / 'scores.npz', allow_pickle=False) as z:
        for key, x in arr.items():
            np.testing.assert_array_equal(x, z[key])
    return card, arr


if __name__ == '__main__':
    with a.train.threadpool_limits(1):
        lock()
