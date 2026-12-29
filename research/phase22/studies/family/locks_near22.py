"""Lock equal-opportunity F5 availability, training-only calibrations and validation rules."""

import os
import numpy as np
from scipy.special import expit, betaincinv

import retrieve_near22 as R
import locks_family22 as L

N = R.n
D = R.D
TR, VA, TE = D.TR, D.VA, D.TE
FOLDER = R.REPORT / 'locked'
def matched_lock():
    return D.digest(L.FOLDER/'lock.json')
CHOICE = 'nested_lower'
CAL = 'lower_tail'
LABELS = ('tail', 'contrast', 'credible', 'logistic', 'guarded')
COEFFICIENT = 8.0
ALPHA = 0.10
MIN_SUPPORT = 24


def code():
    names = ['locks_near22.py', 'retrieve_near22.py', 'NEAR.md']
    return dict(
        local={k: D.digest(N.a.HERE / k) for k in names},
        previous=matched_lock(),
        old=L.source(),
        training=D.digest(R.ROOT / 'receipt.json'),
        bindings=D.digest(N.a.HERE/'bindings.json'),
    )


def margins(x):
    assert x.shape[:3] == (6, 2, 3) and np.isfinite(x).all()
    mu = x.mean((0, 2))
    sd = x.std((0, 2))
    within = np.sqrt(x.var(axis=2).mean(axis=0))
    between = x.mean(2).std(axis=0)
    np.testing.assert_allclose(sd**2, within**2 + between**2, rtol=1.0e-11, atol=1.0e-12)
    return dict(
        nested_mean=mu.mean(0),
        nested_min=mu.min(0),
        nested_lower=(mu - sd).min(0),
        nested_within=(mu - within).min(0),
        nested_between=(mu - between).min(0),
        nested_half=(mu - 0.5 * sd).min(0),
        nested_strict=(mu - 1.5 * sd).min(0),
        large_mean=x[0].mean((0, 1)),
        large_min=x[0].mean(1).min(0),
        large_lower=(x[0].mean(1) - x[0].std(1)).min(0),
        nested_specific=mu[0],
        nested_ranking=mu[1],
    )


def logistic(x, y, q, group):
    # Penalise departures from identity calibration on the raw margin scale.
    # Bounded offset and slope. Cluster covariance excludes the queried protein.
    z = np.column_stack([np.ones(len(x)), x])
    query = np.column_stack([np.ones(len(q)), q])
    prior = COEFFICIENT * np.eye(2)
    beta = np.zeros(2)

    def cost(v):
        f = x + z @ v
        return np.logaddexp(0, f).sum() - y @ f + 0.5 * v @ prior @ v

    for j in range(50):
        p = expit(x + z @ beta)
        grad = z.T @ (p - y) + prior @ beta
        H = z.T @ (z * (p * (1 - p))[:, None]) + prior
        if np.max(np.abs(grad)) < 1.0e-5:
            break
        step = np.linalg.solve(H, grad)
        rate = 1.0
        start = cost(beta)
        while cost(beta - rate * step) > start + 1.0e-9:
            rate *= 0.5
            assert rate > 1e-9
        beta -= rate * step
    else:
        raise RuntimeError('calibration failed to converge')
    Hinv = np.linalg.inv(H)
    groups, ids = np.unique(group, return_inverse=True)
    k = len(groups)
    assert k > 2 and len(x) > MIN_SUPPORT and cost(beta) <= cost(np.zeros(2)) + 1.0e-7
    score = np.zeros((k, 2))
    np.add.at(score, ids.ravel(), z * (p - y)[:, None])
    score -= score.mean(0)
    V = Hinv @ (score.T @ score) @ Hinv * k / (k - 1)
    predictive = q + query @ beta
    uncertainty = np.sqrt(np.maximum(np.sum(query * (query @ V), 1), np.sum(query * (query @ Hinv), 1)))
    assert (uncertainty > 0).all()
    return expit(predictive), expit(predictive - uncertainty)


def calibrate(x, y, t, q):
    assert set(np.unique(y)) == {0, 1}
    p0, p1 = L.conformal(x, y, q).T
    # Fixed lower-tail estimate on reports, monotonised along increasingly selective thresholds.
    # Do not estimate a tail from fewer than 24 calibration rows.
    order = np.argsort(-x, kind='stable')
    end = np.flatnonzero(np.r_[np.diff(x[order]) != 0, True])
    reports = np.cumsum(y[order], dtype='d')[end]
    missed = end + 1 - reports
    valid = end + 1 >= MIN_SUPPORT
    credible = betaincinv(reports[valid] + 0.5, missed[valid] + 0.5, ALPHA)
    envelope = np.maximum.accumulate(credible[::-1])
    grid = x[order][end][valid][::-1]
    idx = np.searchsorted(grid, q, side='right') - 1
    floor = np.where(idx >= 0, envelope[idx.clip(0)], betaincinv(y.sum() + 0.5, len(y) - y.sum() + 0.5, ALPHA))
    central, lower = logistic(x, y, q, t)
    result = np.column_stack([1 - p0, p1 / (p0 + p1), floor, central, lower])
    assert result.shape == (len(q), 5) and np.isfinite(result).all() and 0 <= result.min() <= result.max() <= 1
    return result


def predict(logits, y, t, outer):
    n = len(y)
    assigned = outer[t]
    records = []
    keys = ('nested_mean', 'nested_lower')
    fields = {k: np.full((len(t), len(LABELS)), np.nan) for k in keys}
    for i in range(N.OUTER):
        block = np.flatnonzero(assigned == i)
        eligible = block[block < n]
        assert len(eligible) == n // N.OUTER
        # All previously unseen proteins in a block get the same clean calibration subset.
        known = np.unique(t[eligible])
        unseen = block[~np.isin(t[block], known)]
        parts = [(unseen, eligible)]
        parts.extend((block[t[block] == target], eligible[t[eligible] != target]) for target in known)
        sample = []
        for test, train in parts:
            if not len(test):
                continue
            assert np.all(train < n) and not np.intersect1d(t[train], t[test]).size
            assert np.all(assigned[train] == i) and np.all(assigned[test] == i)
            sample.append((len(train), int(y[train].sum()), len(np.unique(t[train]))))
            for key in keys:
                assert np.isnan(fields[key][test]).all()
                fields[key][test] = calibrate(logits[key][train], y[train], t[train], logits[key][test])
        x = np.array(sample)
        records.append(
            dict(
                block=i,
                retained=int(len(eligible)),
                receptors=len(known),
                applied=len(block),
                min_rows=int(x[:, 0].min()),
                max_rows=int(x[:, 0].max()),
                min_reports=int(x[:, 1].min()),
                min_sampled=int((x[:, 0] - x[:, 1]).min()),
                min_proteins=int(x[:, 2].min()),
            )
        )
    adjusted = {}
    for key, values in fields.items():
        assert np.isfinite(values).all()
        adjusted.update(
            {key.removeprefix('nested_') + '_' + name: value for name, value in zip(LABELS, values.T, strict=True)}
        )
    return adjusted, records


def prior():
    card, vals = L.restore(matched_lock())
    names = list(L.anchors()) + ['random_mean', 'apart_lower', 'apart_mean']
    return {name: vals['scores'][:, card['methods'].index(name)] for name in names}, vals


def lock():
    assert __debug__ and 'F5_REVIEW' not in os.environ and not FOLDER.exists()
    receipt = code()
    R.validate()
    anchors, old = prior()
    d, t, g, y = D.packet()
    with np.load(R.ROOT / 'models.npz', allow_pickle=False) as z:
        x = z['margins']
    with np.load(R.ROOT / 'roles.npz', allow_pickle=False) as z:
        outer = z['outer']
    raw = margins(x)
    values = {k: expit(v) for k, v in raw.items()}
    cal, roles = predict(raw, y, t, outer)
    values.update(cal)
    assert len(values) == 22
    scores = {**anchors, **{k: v[TR:] for k, v in values.items()}}
    valid = D.validation()
    policies, choices, sets = L.grade_rules(scores, old['frequency'][TR:], valid)
    meta = {k: old[k] for k in ('exposure', 'frequency', 'nearest', 'affinity')}
    assert len(scores) == 30
    arrays = dict(
        methods=np.array(list(scores)),
        scores=np.column_stack(list(scores.values())),
        grouped=np.array(list(values)),
        oof=np.column_stack(list(values.values()))[:TR],
        decisions=choices,
        calibrated_sets=sets,
        **meta,
    )
    assert receipt == code()
    FOLDER.mkdir(parents=True, exist_ok=False)
    R.S.save(FOLDER / 'choices.npz', arrays)
    D.save_rows(FOLDER / 'calibration.tsv', roles)
    card = dict(
        source=receipt,
        reviewed=False,
        training=TR,
        validation=VA,
        application=TE,
        development='already_reviewed_F5',
        classifier=CHOICE,
        calibration=CAL,
        validation_labels=D.array_digest(valid),
        methods=list(scores),
        policies=policies,
        calibration_roles=D.digest(FOLDER / 'calibration.tsv'),
        out=D.digest(FOLDER / 'choices.npz'),
        vectors={k: D.array_digest(v) for k, v in arrays.items()},
        scores={k: D.array_digest(v) for k, v in scores.items()},
    )
    R.S.save(FOLDER / 'lock.json', card)
    print('Near-complete lock', len(scores), D.digest(FOLDER / 'lock.json'))


def restore(pin):
    assert D.digest(FOLDER / 'lock.json') == pin
    card = R.S.get(FOLDER / 'lock.json')
    assert (
        card['source'] == code()
        and not card['reviewed']
        and card['validation_labels'] == D.array_digest(D.validation())
    )
    assert card['calibration_roles'] == D.digest(FOLDER / 'calibration.tsv') and card['out'] == D.digest(
        FOLDER / 'choices.npz'
    )
    with np.load(FOLDER / 'choices.npz', allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    assert {k: D.array_digest(v) for k, v in arrays.items()} == card['vectors']
    assert card['methods'] == arrays['methods'].tolist()
    scores = dict(zip(card['methods'], arrays['scores'].T, strict=True))
    assert {k: D.array_digest(v) for k, v in scores.items()} == card['scores']
    anchors, old = prior()
    for key, before in anchors.items():
        np.testing.assert_array_equal(before, scores[key])
    policies, choices, sets = L.grade_rules(scores, arrays['frequency'][TR:], D.validation())
    assert policies == card['policies']
    np.testing.assert_array_equal(choices, arrays['decisions'])
    np.testing.assert_array_equal(sets, arrays['calibrated_sets'])
    return card, arrays


if __name__ == '__main__':
    with R.S.threadpool_limits(1):
        lock()
