"""Construct score-only, support-only and paired score-change predictors."""

import numpy as np
from scipy.special import expit

ARMS = ('scores', 'marginal', 'paired', 'rotated')
MODAL = ('report', 'distinct', 'sampled', 'protein')
LOSSES = ('specific', 'ranking')
CAUTIONS = ('full', 'half', 'veto', 'caution')


def summary(raw, signal, rotate=False):
    # raw has axes objective, bank, start and row. Bank 5 is the complete outer fit.
    assert raw.shape == (2, 6, 3, len(signal)) and signal.shape == (len(signal), 4, 5)
    assert np.isfinite(signal).all() and np.isfinite(raw).all()
    mu = raw.mean((1, 2))
    sd = raw.std((1, 2))
    base = (mu - sd).min(0)
    per_mean = raw.mean(2)
    per_sd = raw.std(2)
    per_blind = (per_mean - per_sd).min(0)
    sort = np.sort(per_blind[:5], axis=0)
    low = sort[0]
    cvar = sort[:2].mean(0)
    all_means = per_mean.mean(0)
    blind = per_blind[5]
    assert np.all(cvar >= low)
    score = dict(
        margin=base,
        full=blind,
        all_mean=mu.mean(0),
        spread=mu.max(0) - mu.min(0),
        weakest=low,
        tail=cvar,
        median=sort[2],
        strongest=sort[4],
        total_range=sort[4] - low,
    )
    sensitivity = {}
    for i, k in enumerate(LOSSES):
        x = per_mean[i, :5].T
        r = per_mean[i, 5]
        z = per_sd[i, :5].T
        for name, b in dict(
            average=mu[i],
            sd=sd[i],
            full=r,
            full_spread=per_sd[i, 5],
            low=x.min(1),
            high=x.max(1),
            mean=x.mean(1),
            across=x.std(1),
            within=z.mean(1),
            maximum=z.max(1),
        ).items():
            score[k + '_' + name] = b
        sensitivity[k] = r[:, None] - x
    sensitivity['mean'] = all_means[5, :, None] - all_means[:5].T
    sensitivity['lower'] = blind[:, None] - per_blind[:5].T
    marginal = {}
    paired = {}
    stress = dict(raw=base, worst=low, tail=cvar)
    for j, k in enumerate(MODAL):
        q = signal[:, j].astype('d')
        lo, two, top = np.sort(q, axis=1)[:, [0, -2, -1]].T
        gap = top - two
        share = gap / np.maximum(top, 1.0e-12)
        idx = np.argmax(q, axis=1)
        blend = np.sum(q * q, axis=1)
        for name, b in dict(
            peak=top,
            second=two,
            low=lo,
            gap=gap,
            fraction=share,
            mean=q.mean(1),
            sd=q.std(1),
            effective=q.sum(1) ** 2 / np.maximum(blend, 1.0e-12),
        ).items():
            marginal[k + '_' + name] = b
        # A deterministic cyclic shift moves the chosen deletion to the next bank.
        shift = 1 if rotate else 0
        focus = (idx + shift) % 5
        vals = np.roll(q, shift, axis=1)
        assert np.array_equal(vals[np.arange(len(q)), focus], top)
        weights = vals**2 / np.maximum(blend[:, None], 1.0e-12)
        remove = per_blind[focus, np.arange(len(q))]
        if k == 'report':
            stress['removed'] = np.minimum(base, remove)
            stress['depend'] = base - share * np.maximum(0, blind - remove)
        if k in ('sampled', 'protein'):
            stress['removed_' + k] = np.minimum(base, remove)
        paired[k + '_removed'] = remove
        for name, matrix in sensitivity.items():
            delta = matrix[np.arange(len(q)), focus]
            cov = ((matrix - matrix.mean(1)[:, None]) * vals).mean(1)
            for key, f in dict(
                loss=delta,
                relative=share * delta,
                excess=delta - matrix.mean(1),
                cov=cov,
                weighted=(weights * matrix).sum(1),
            ).items():
                paired[k + '_' + name + '_' + key] = f
    marginal['contrast'] = marginal['report_peak'] - marginal['sampled_peak']
    marginal['direct'] = marginal['report_peak'] - marginal['distinct_peak']
    marginal['second_contrast'] = marginal['report_second'] - marginal['sampled_second']
    assert np.isfinite(np.array(list(paired.values()))).all()
    return score, marginal, paired, stress


def derive(raw, signals):
    score, support, coupled, tests = summary(raw, signals)
    baseline, check, rotated, control = summary(raw, signals, True)
    for key, v in score.items():
        np.testing.assert_array_equal(v, baseline[key])
    for key, v in support.items():
        np.testing.assert_array_equal(v, check[key])
    assert list(coupled) == list(rotated)
    assert not any(k in score for k in support) and not any(k in support or k in score for k in coupled)
    marginal = {**score, **support}
    panels = {
        'scores': score,
        'marginal': marginal,
        'paired': {**marginal, **coupled},
        'rotated': {**marginal, **rotated},
    }
    matrix = {k: np.column_stack(list(v.values())).astype('f') for k, v in panels.items()}
    labels = {k: list(v) for k, v in panels.items()}
    prefix = len(marginal)
    np.testing.assert_array_equal(matrix['paired'][:, :prefix], matrix['rotated'][:, :prefix])
    assert labels['paired'] == labels['rotated']
    scores = {k: expit(v) for k, v in tests.items()}
    for k in ('removed', 'depend'):
        scores['rotated_' + k] = expit(control[k])
    return score['margin'], matrix, labels, scores


def policies(offset, adjustments):
    assert adjustments.shape == (len(ARMS), 3, len(offset))
    outcomes = {}
    for k, x in zip(ARMS, adjustments, strict=True):
        delta = x.mean(0)
        votes = [delta, delta * 0.5, np.minimum(delta, 0), np.minimum(delta - x.std(0), 0)]
        for suffix, v in zip(CAUTIONS, votes, strict=True):
            outcomes[k + '_' + suffix] = expit(offset + v)
        assert np.all(outcomes[k + '_veto'] <= expit(offset))
        assert np.all(outcomes[k + '_caution'] <= outcomes[k + '_veto'])
    return outcomes
