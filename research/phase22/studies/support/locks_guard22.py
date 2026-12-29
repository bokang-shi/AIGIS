"""Create and seal the deletion-impact interventions and learned reliability rules."""

import os
import numpy as np
import guard_train22 as train
import locks_pair22 as before

h, f = train.h, train.f
D, cfg, old = h.D, h.cfg, before.old
TR, V, N = h.tr, h.v, h.n
FOLDER = train.ROOT / 'locked'
PRIOR = before.PRIOR
PRIMARY = 'B_paired_veto'
REPLICATION = 'A_paired_veto'
STRESS = 'B_removed'
threadpool_limits = train.threadpool_limits


def choose(values, y, fold, g, t):
    rows = []
    for name, x in values.items():
        calls, limits = before.holdout(y, x[:V], fold)
        measures = before.policy_summary(y, calls, g, t)
        control = name.startswith('rotated_') or name.endswith('_sampled')
        rows.append(
            dict(
                method=name,
                negative_control=control,
                **measures,
                **{'cut' + str(i): float(v) for i, v in enumerate(limits)},
            )
        )
    best = before.choose(rows)
    return rows, best


def sources():
    return dict(
        guard=train.source(),
        receipt=cfg.sha(train.ROOT / 'receipt.json'),
        choice=cfg.sha(cfg.HERE / 'locks_guard22.py'),
        controls=before.code(),
    )


def build():
    pack, forecast = train.verified()
    scores, past = before.initial()
    root = list(scores)
    records = []
    winners = {}
    y = D.validation()
    t, g = pack['t'][TR : TR + V], pack['g'][TR : TR + V]
    fold = pack['validation'][t]
    for who in ('B', 'A'):
        offset, matrix, names, tests = f.derive(pack[who + '_margins'], pack[who + '_signals'])
        assert cfg.load(train.ROOT / 'receipt.json')['keys'] == names
        values = {k: v[TR:] for k, v in tests.items()}
        del matrix
        values.update(f.policies(offset[TR:], forecast[who]))
        prior = 'H_' + who + '_cautious'
        np.testing.assert_array_equal(values['raw'], scores[prior])
        assert len(values) == 25
        rows, best = choose(values, y, fold, g, t)
        winners[who] = prior if best == 'raw' else who + '_' + best
        records.extend([dict(source=who, **r) for r in rows])
        scores.update({who + '_' + k: v for k, v in values.items() if k != 'raw'})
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
    assert len(scores) == 62 and len(records) == 50
    for k in PRIOR:
        np.testing.assert_array_equal(
            calls[:, :, root.index(k)], past['decisions'][:, :, past['methods'].tolist().index(k)]
        )
    return dict(
        source=sources(),
        reviewed=False,
        training=TR,
        validation=V,
        application=N,
        development='previously_reviewed_F5',
        fold_seed=before.SEED,
        validation_labels=cfg.sig(y),
        methods=list(scores),
        policies=thresholds,
        selection=records,
        winners=winners,
        primary=PRIMARY,
        replication=REPLICATION,
        stress=STRESS,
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
    for r in card['selection']:
        if r['selected'] or r['method'] in ('raw', 'paired_veto', 'removed'):
            print(
                r['source'],
                r['method'],
                r['selected'],
                *[round(r[k], 5) for k in ('precision', 'recall', 'mcc', 'bound')],
            )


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
