"""Score the exact matched Komet and AIGIS omissions before viewing any assessment label."""

import os
import numpy as np
import controls_km22 as study
import margins_km22 as bridge

c, fit, h, D = study.c, study.fit, study.h, study.D
TR, V, N = study.TR, study.V, study.N
PREVIOUS = (*study.old.PRIOR, 'H_A_cautious', 'B_both_full', 'B_both_half', 'A_both_full', 'A_both_half')
LOCATION = study.ROOT / 'locked'
TEMPLATES = ('specific', 'ranking', 'komet')
MATCH = ('B_both_full', 'B_komet_mean')
EQUAL = [
    (f'{arm}_{k}_{level}', f'{arm}_komet_{level}')
    for arm in ('B', 'A')
    for k in ('specific', 'ranking')
    for level in ('mean', 'conservative', 'outer', 'full', 'half')
]


def provenance():
    return dict(
        earlier=study.sources(),
        decision=c.digest(c.HERE / 'locks_km22.py'),
        integrity=c.digest(c.HERE / 'margins_km22.py'),
        support=c.digest(study.old.FOLDER / 'lock.json'),
        matching=c.digest(study.ROOT / 'completed/completed.json'),
        pilot=c.digest(study.ROOT / 'pilot/pilot.json'),
        correction={k: c.digest(study.ROOT / 'calibrationA' / k / 'receipt.json') for k in TEMPLATES},
    )


def prepared(pack, raw, archive):
    return {k: archive['scores'][:, raw['methods'].index(k)] for k in PREVIOUS}


def build():
    pack, reference, base = study.previous()
    bank = prepared(pack, reference, base)
    fresh, old, independent, prior = bridge.direct(pack)
    np.testing.assert_array_equal(old, bank['Komet'])
    bank['Komet_fresh'] = fresh
    shifts = []
    for who, left, right in zip([*c.STARTS, 'mean'], [*independent, fresh], [*prior, old], strict=True):
        for scope, idx in (('validation', slice(None, V)), ('development', slice(V, None))):
            delta = left[idx].astype('d') - right[idx].astype('d')
            shifts.append(
                dict(
                    start=who,
                    panel=scope,
                    n=len(delta),
                    max_abs=float(np.abs(delta).max()),
                    mean_abs=float(np.abs(delta).mean()),
                    root_mean_square=float(np.sqrt(np.mean(delta**2))),
                    correlation=float(np.corrcoef(left[idx], right[idx])[0, 1]),
                )
            )
    for who in ('B', 'A'):
        earlier = pack[who + '_margins']
        conservative = study.expit((earlier.mean((1, 2)) - earlier.std((1, 2))).min(0)[TR:])
        np.testing.assert_array_equal(conservative, bank['H_' + who + '_cautious'])
        bank[who + '_both_mean'] = earlier.mean((0, 1, 2))[TR:]
        bank[who + '_both_outer'] = earlier[:, 5].mean((0, 1))[TR:]
    for template in TEMPLATES:
        bank.update(study.verified(pack, template))
    assert len(bank) == len(PREVIOUS) + 35
    y = D.validation()
    policy, calls, sets = study.old.old.L.grade_rules(bank, base['frequency'][TR:], y)
    for who in PREVIOUS:
        idx = list(bank).index(who)
        np.testing.assert_array_equal(calls[:, :, idx], base['decisions'][:, :, reference['methods'].index(who)])
    keep = {k: base[k] for k in ('exposure', 'frequency', 'nearest', 'affinity')}
    arrays = dict(
        methods=np.array(list(bank)),
        scores=np.column_stack(list(bank.values())),
        grouped=np.array([], dtype='U1'),
        oof=np.empty((TR, 0)),
        decisions=calls,
        calibrated_sets=sets,
        **keep,
    )
    card = dict(
        source=provenance(),
        reviewed=False,
        development='previously_reviewed_F5',
        training=TR,
        validation=V,
        application=N,
        validation_labels=c.vector(y),
        methods=list(bank),
        policies=policy,
        drift=shifts,
        primary=list(MATCH),
        controls=[list(p) for p in EQUAL],
        scores={k: c.vector(z) for k, z in bank.items()},
        vectors={k: c.vector(z) for k, z in arrays.items()},
    )
    return card, arrays


def lock():
    assert __debug__ and 'F5_REVIEW' not in os.environ and not LOCATION.exists()
    card, arrays = build()
    assert card['source'] == provenance()
    LOCATION.mkdir(parents=True, exist_ok=False)
    h.cfg.save(LOCATION / 'choices.npz', arrays)
    h.cfg.save(LOCATION / 'lock.json', dict(card, out=c.digest(LOCATION / 'choices.npz')))
    print('Sealed', len(card['methods']), c.digest(LOCATION / 'lock.json'))


def restore(pin):
    assert __debug__ and c.digest(LOCATION / 'lock.json') == pin
    card = c.read(LOCATION / 'lock.json')
    assert card['out'] == c.digest(LOCATION / 'choices.npz')
    issued, exact = build()
    assert card == dict(issued, out=card['out'])
    with np.load(LOCATION / 'choices.npz', allow_pickle=False) as z:
        assert set(z.files) == set(exact)
        for k, v in exact.items():
            np.testing.assert_array_equal(v, z[k])
    return card, exact


if __name__ == '__main__':
    with study.train.threadpool_limits(1):
        lock()
