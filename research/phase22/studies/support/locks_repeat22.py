"""Seal a pre-declared cross of calibration allocations and boosting seeds."""

import os
import numpy as np
from scipy.special import expit
import repeat_guard22 as fit
import locks_guard22 as earlier

h, f = fit.h, fit.f
D, cfg = fit.D, fit.cfg
old = earlier.old
TR, V, N = h.tr, h.v, h.n
FOLDER = fit.ROOT / 'locked'
PRIOR = earlier.PRIOR
PRIMARY = 'B_both_full'
SECONDARY = 'B_both_half'
REPLICATION = 'A_both_full'
threadpool_limits = fit.previous.threadpool_limits


def policy(base, correction):
    assert correction.shape == (fit.M, fit.M, 3, N + V)
    mean = correction.mean(2)
    bank = {f'r{r}s{s}': mean[r, s] for r in range(fit.M) for s in range(fit.M)}
    bank.update(
        both=mean[1:, 1:].mean((0, 1)), groups=mean[1:, 0].mean(0), starts=mean[0, 1:].mean(0), all=mean.mean((0, 1))
    )
    assert len(bank) == 20
    return {
        name + '_' + label: expit(base + scale * value)
        for name, value in bank.items()
        for label, scale in [('full', 1.0), ('half', 0.5)]
    }


def source():
    return dict(
        program=cfg.sha(cfg.HERE / 'locks_repeat22.py'),
        methods=fit.source(),
        receipt=cfg.sha(fit.ROOT / 'receipt.json'),
        prior=cfg.sha(earlier.FOLDER / 'lock.json'),
        selection=earlier.sources(),
    )


def build():
    pack, predictions = fit.verified()
    receipt = cfg.load(earlier.FOLDER / 'lock.json')
    assert receipt['source'] == earlier.sources() and not receipt['reviewed']
    assert cfg.sha(earlier.FOLDER / 'choices.npz') == receipt['out']
    with np.load(earlier.FOLDER / 'choices.npz', allow_pickle=False) as z:
        baseline = z['scores']
        assert cfg.sig(baseline) == receipt['vectors']['scores']
    scores, past = earlier.before.initial()
    own = list(scores)
    for who in ('B', 'A'):
        raw = pack[who + '_margins']
        offset = (raw.mean((1, 2)) - raw.std((1, 2))).min(0)[TR:]
        np.testing.assert_array_equal(expit(offset), scores['H_' + who + '_cautious'])
        methods = policy(offset, predictions[who])
        for kind in ('half', 'full'):
            expected = baseline[:, receipt['methods'].index(who + '_scores_' + kind)]
            np.testing.assert_array_equal(methods['r0s0_' + kind], expected)
        scores.update({who + '_' + k: x for k, x in methods.items()})
    y = D.validation()
    thresholds, calls, sets = old.L.grade_rules(scores, past['frequency'][TR:], y)
    keep = {k: past[k] for k in ('exposure', 'frequency', 'nearest', 'affinity')}
    arrays = dict(
        methods=np.array(list(scores)),
        scores=np.column_stack(list(scores.values())),
        grouped=np.array([], dtype='U1'),
        oof=np.empty((TR, 0)),
        decisions=calls,
        calibrated_sets=sets,
        **keep,
    )
    assert len(scores) == 94
    for k in PRIOR:
        np.testing.assert_array_equal(
            calls[:, :, own.index(k)], past['decisions'][:, :, past['methods'].tolist().index(k)]
        )
    return dict(
        source=source(),
        reviewed=False,
        training=TR,
        validation=V,
        application=N,
        development='previously_reviewed_F5',
        validation_labels=cfg.sig(y),
        methods=list(scores),
        policies=thresholds,
        primary=PRIMARY,
        secondary=SECONDARY,
        replication=REPLICATION,
        vectors={k: cfg.sig(v) for k, v in arrays.items()},
        scores={k: cfg.sig(v) for k, v in scores.items()},
    ), arrays


def lock():
    assert __debug__ and 'F5_REVIEW' not in os.environ and not FOLDER.exists()
    card, arrays = build()
    FOLDER.mkdir(parents=True, exist_ok=False)
    cfg.save(FOLDER / 'choices.npz', arrays)
    cfg.save(FOLDER / 'lock.json', dict(card, out=cfg.sha(FOLDER / 'choices.npz')))
    print('Sealed', len(card['methods']), cfg.sha(FOLDER / 'lock.json'))


def restore(pin):
    assert __debug__ and cfg.sha(FOLDER / 'lock.json') == pin
    card = cfg.load(FOLDER / 'lock.json')
    assert card['out'] == cfg.sha(FOLDER / 'choices.npz')
    expected, exact = build()
    assert card == dict(expected, out=card['out'])
    with np.load(FOLDER / 'choices.npz', allow_pickle=False) as z:
        assert set(z.files) == set(exact)
        for k, v in exact.items():
            np.testing.assert_array_equal(v, z[k])
    return card, exact


if __name__ == '__main__':
    with threadpool_limits(1):
        lock()
