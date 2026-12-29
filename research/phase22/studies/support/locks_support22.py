"""Seal every support learner margin, workload and validation cutoff before application review."""

import os
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

import support_packet22 as cfg
import get_support22 as r
import locks_near22 as old

D = cfg.data
TR, VA, TE = cfg.TR, cfg.VA, cfg.TE
CHOICE = 'network_lower'
PLUS = 'combined_lower'
FOLDER = r.REPORT / 'locked'
REFERENCE = r.local.base_seal()
BANK = '4bc93f82fbaf05f02754d36aaa780ba7fcdbad6d18e8f6012fab53b244e0be6e'
PRIOR = (
    'Komet',
    'AIGIS',
    'A_support',
    'H_B_cautious',
    'D_eligible_cautious',
    'random_mean',
    'apart_lower',
    'apart_mean',
    'nested_lower',
    'mean_contrast',
    'large_lower',
    'large_mean',
    'large_min',
)


def code():
    names = ['get_support22.py', 'locks_support22.py']
    return dict(
        local={k: cfg.sha(cfg.HERE / k) for k in names},
        previous=REFERENCE,
        bank=BANK,
        earlier=old.code(),
        sources=cfg.sources(),
        receipt=cfg.sha(r.ROOT / 'receipt.json'),
        bindings=cfg.sha(r.local.BINDINGS),
        margins=cfg.sha(r.ROOT / 'models.npz'),
    )


def earlier():
    card, vals = old.restore(REFERENCE)
    keep = {k: vals['scores'][:, card['methods'].index(k)] for k in PRIOR}
    assert cfg.sha(old.R.ROOT / 'models.npz') == BANK
    with np.load(old.R.ROOT / 'roles.npz', allow_pickle=False) as z:
        assert cfg.sig(z['outer']) == cfg.LAYOUT
    with np.load(old.R.ROOT / 'models.npz', allow_pickle=False) as z:
        x = z['margins']
    v = old.margins(x)
    for name in ['large_lower', 'large_mean', 'large_min']:
        np.testing.assert_array_equal(expit(v[name][TR:]), keep[name])
        np.testing.assert_array_equal(expit(v[name][:TR]), vals['oof'][:, vals['grouped'].tolist().index(name)])
    return keep, vals, x[0]


def rule(x):
    assert x.shape == (2, 3, cfg.ALL) and np.isfinite(x).all()
    mu = x.mean(1)
    sd = x.std(1)
    return dict(
        lower=(mu - sd).min(0),
        minimum=mu.min(0),
        mean=mu.mean(0),
        binary=mu[0],
        conditional=mu[1],
        binary_lower=mu[0] - sd[0],
        conditional_lower=mu[1] - sd[1],
    )


def predict(x, z):
    n, b = [rule(v.astype('d')) for v in (x, z)]
    values = {'network_' + k: v for k, v in n.items()}
    for name in ('mean', 'lower', 'minimum'):
        values['combined_' + name] = 0.5 * (n[name] + b[name])
    values['require_both'] = np.minimum(n['lower'], b['lower'])
    assert len(values) == 11
    return {k: expit(v) for k, v in values.items()}


def decisions(keep, past, values):
    assert not set(keep).intersection(values)
    scores = {**keep, **{k: v[TR:] for k, v in values.items()}}
    validation = D.validation()
    rules, calls, p = old.L.grade_rules(scores, past['frequency'][TR:], validation)
    meta = {k: past[k] for k in ('exposure', 'frequency', 'nearest', 'affinity')}
    prof = dict(
        methods=np.array(list(scores)),
        scores=np.column_stack(list(scores.values())),
        grouped=np.array(list(values)),
        oof=np.column_stack(list(values.values()))[:TR],
        decisions=calls,
        calibrated_sets=p,
        **meta,
    )
    for j, key in enumerate(keep):
        k = past['methods'].tolist().index(key)
        np.testing.assert_array_equal(calls[:, :, j], past['decisions'][:, :, k])
        np.testing.assert_array_equal(p[:, :, :, j], past['calibrated_sets'][:, :, :, k])
    return rules, scores, prof


def build():
    r.verify()
    keep, previous, baseline = earlier()
    with np.load(r.ROOT / 'models.npz', allow_pickle=False) as z:
        values = predict(z['margins'], baseline)
    rules, scores, arrays = decisions(keep, previous, values)
    assert CHOICE in values and PLUS in values
    return dict(
        source=code(),
        reviewed=False,
        training=TR,
        validation=VA,
        application=TE,
        development='previously_reviewed_F5',
        layout=cfg.LAYOUT,
        omitted=775,
        training_bank=18600,
        objective_replicates=3,
        primary=CHOICE,
        hybrid=PLUS,
        validation_labels=cfg.sig(D.validation()),
        methods=list(scores),
        policies=rules,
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
    assert cfg.sha(FOLDER / 'choices.npz') == card['out']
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
