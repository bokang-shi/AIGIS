"""Select the A or B omission assignment once per receptor using only retained receptor evidence."""

import os
import numpy as np

import controls_km22 as study

D, c, h, prior = study.D, study.c, study.h, study.old
TR, V, N = study.TR, study.V, study.N
FOLDER = study.ROOT / 'route/locked'
SEED = 519211
GAP = 0.05
PREVIOUS = (*prior.PRIOR, 'H_A_cautious', 'B_both_full', 'A_both_full', 'B_both_half', 'A_both_half')
ROLES = {
    'full': ('A_both_full', 'B_both_full'),
    'half': ('A_both_half', 'B_both_half'),
    'earlier': ('H_A_cautious', 'H_B_cautious'),
}
MAIN = 'full_rescue_B'
COMPARISON = ('full_prefer', 'full_avoid')


def affinities(pack):
    t = pack['t']
    active = np.unique(t[:TR])
    # Affinity does not depend on the report labels or submitted-library frequencies.
    matrix = h.cfg.prior.kernel()
    with np.load(D.check('core', 'protein.npz'), allow_pickle=False) as z:
        preferred = h.prior.foundation.assign(z['seq'], SEED) % 2 == 0
    maximum = {}
    summary = {}
    for arm in ('A', 'B'):
        allocation = pack[arm]
        values = np.full((len(matrix), 2), np.nan)
        for i in range(5):
            allowed = active[allocation[active] != i]
            receiving = np.flatnonzero(allocation == i)
            assert not np.intersect1d(receiving, allowed).size
            q = matrix[np.ix_(receiving, allowed)].astype('d')
            top = np.partition(q, -8, axis=1)[:, -8:]
            values[receiving, 0] = top.max(1)
            values[receiving, 1] = np.sqrt(np.mean(top**2, 1))
        assert np.all(np.isfinite(values)) and values.min() > 0
        np.testing.assert_array_equal(values[t, 0], pack[arm + '_signals'][:, 3, :].max(1))
        maximum[arm], summary[arm] = values.T
    return preferred, maximum['A'] - maximum['B'], summary['A'] - summary['B']


def routes(tie, d, z):
    return dict(
        hash=tie,
        nearest=np.where(d == 0, tie, d > 0),
        further=np.where(d == 0, tie, d < 0),
        eight=np.where(z == 0, tie, z > 0),
        opposite_eight=np.where(z == 0, tie, z < 0),
        rescue_B=(d >= GAP),
        rescue_A=(d > -GAP),
        prefer=np.where(abs(d) >= GAP, d > 0, tie),
        avoid=np.where(abs(d) >= GAP, d < 0, tie),
    )


def stages(pack, baseline, anchors):
    t = pack['t'][TR:]
    tie, d, z = affinities(pack)
    who = routes(tie, d, z)
    group = np.where(d >= GAP, 1, np.where(d <= -GAP, -1, 0)).astype('i4')
    np.testing.assert_array_equal(who['prefer'] != who['avoid'], group != 0)
    profiles = {}
    distribution = []
    for k, indicator in who.items():
        for label, sl in (('validation', slice(None, V)), ('development', slice(V, None))):
            row = t[sl]
            units = np.unique(row)
            distribution.append(
                dict(
                    method=k,
                    panel=label,
                    proteins=len(units),
                    pairs=len(row),
                    calls_A=int(indicator[row].sum()),
                    calls_B=int((~indicator[row]).sum()),
                    receive_A=int(indicator[units].sum()),
                    receive_B=int((~indicator[units]).sum()),
                    eligible_difference_pairs=int((group[row] != 0).sum()),
                    eligible_difference_receptors=int((group[units] != 0).sum()),
                )
            )
    for label, (baseA, baseB) in ROLES.items():
        A, B = anchors[baseA], anchors[baseB]
        for k, indicator in who.items():
            profiles[label + '_' + k] = np.where(indicator[t], A, B)
        np.testing.assert_array_equal(
            profiles[label + '_prefer'][group[t] == 0], profiles[label + '_avoid'][group[t] == 0]
        )
        profiles[label + '_two_routes'] = (A + B) * 0.5
    return profiles, distribution, dict(challenge=group[t], rules=np.stack(list(who.values())), max_gap=d, rms_gap=z)


def metadata():
    return dict(
        source=c.digest(c.HERE / 'locks_routekm22.py'),
        design=c.digest(c.HERE / 'ROUTE.md'),
        parent=c.digest(prior.FOLDER / 'lock.json'),
        sibling=c.digest(c.HERE / 'controls_km22.py'),
        calibration=c.digest(h.ROOT / 'input.json'),
        cut=GAP,
        seed=SEED,
    )


def build():
    pack, card, bank = study.previous()
    previous = {m: bank['scores'][:, card['methods'].index(m)] for m in PREVIOUS}
    extra, distribution, tags = stages(pack, card, previous)
    scores = {**previous, **extra}
    y = D.validation()
    policy, calls, sets = prior.old.L.grade_rules(scores, bank['frequency'][TR:], y)
    for key in PREVIOUS:
        np.testing.assert_array_equal(
            calls[:, :, list(scores).index(key)], bank['decisions'][:, :, card['methods'].index(key)]
        )
    arrays = dict(
        methods=np.array(list(scores)),
        scores=np.column_stack(list(scores.values())),
        grouped=np.array([], dtype='U1'),
        oof=np.empty((TR, 0)),
        decisions=calls,
        calibrated_sets=sets,
        **tags,
        **{k: bank[k] for k in ('exposure', 'frequency', 'nearest', 'affinity')},
    )
    result = dict(
        source=metadata(),
        reviewed=False,
        training=TR,
        validation=V,
        application=N,
        methods=list(scores),
        policies=policy,
        primary=MAIN,
        intervention=list(COMPARISON),
        roles=distribution,
        vectors={k: c.vector(v) for k, v in arrays.items()},
        scores={k: c.vector(v) for k, v in scores.items()},
        development='previously_reviewed_F5',
    )
    return result, arrays


def lock():
    assert __debug__ and 'F5_REVIEW' not in os.environ and not FOLDER.exists()
    card, arrays = build()
    FOLDER.mkdir(parents=True, exist_ok=False)
    h.cfg.save(FOLDER / 'choices.npz', arrays)
    h.cfg.save(FOLDER / 'lock.json', dict(card, out=c.digest(FOLDER / 'choices.npz')))
    print('Sealed', len(card['methods']), c.digest(FOLDER / 'lock.json'))


def restore(pin):
    assert c.digest(FOLDER / 'lock.json') == pin
    card = c.read(FOLDER / 'lock.json')
    assert card['out'] == c.digest(FOLDER / 'choices.npz')
    issued, arrays = build()
    assert card == dict(issued, out=card['out'])
    with np.load(FOLDER / 'choices.npz', allow_pickle=False) as z:
        assert set(z.files) == set(arrays)
        for k, v in arrays.items():
            np.testing.assert_array_equal(v, z[k])
    return card, arrays


if __name__ == '__main__':
    with study.train.threadpool_limits(1):
        lock()
