"""Seal the earlier six-forecast corrections, without application outcomes."""

import os
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

import support_packet22 as cfg
import rank_train22 as study
import get_rank22 as r
import locks_support22 as legal

D = cfg.data
old = legal.old
TR, VA, TE = cfg.TR, cfg.VA, cfg.TE
FOLDER = r.REPORT / 'locked'
PRIOR = legal.PRIOR
CHOICE = 'early_consensus'
PLUS = 'early_single'
BOTH = 'joint_consensus'
CONTRAST = (CHOICE, 'binary_consensus')


def code():
    names = ['get_rank22.py', 'locks_rank22.py', 'get_support22.py', 'locks_support22.py']
    return dict(
        local={name: cfg.sha(cfg.HERE / name) for name in names},
        previous=legal.REFERENCE,
        bank=legal.BANK,
        earlier=old.code(),
        sources=study.sources(),
        receipt=cfg.sha(r.ROOT / 'receipt.json'),
        bindings=cfg.sha(r.local.BINDINGS),
        margins=cfg.sha(r.ROOT / 'models.npz'),
    )


def issued(value, earlier, select):
    assert value.shape == (5, 3, 5, cfg.ALL) and earlier.shape == (5, 2, 3, cfg.ALL)
    assert select.shape == (cfg.ALL,) and select.min() == 0 and select.max() == 4
    idx = np.arange(cfg.ALL)
    base = earlier.mean((1, 2))
    flat = earlier.transpose(1, 0, 2, 3).reshape(2, 15, cfg.ALL)
    raw = dict(
        base_consensus=base.mean(0),
        base_single=base[select, idx],
        base_guard=(flat.mean(1) - flat.std(1)).min(0),
    )
    for n, name in enumerate(study.loss.OBJECTIVES):
        z = value[n]
        single = z.mean(0)[select, idx]
        raw[name + '_single'] = single
        raw[name + '_consensus'] = z.mean((0, 1))
        raw[name + '_guard'] = z.mean((0, 1)) - z.std((0, 1))
    assert len(raw) == 18
    return {k: expit(v) for k, v in raw.items()}


def build():
    r.verify()
    keep, prev, _ = legal.earlier()
    with np.load(old.R.ROOT / 'models.npz', allow_pickle=False) as z:
        source = z['margins'][1:]
    with np.load(r.ROOT / 'models.npz', allow_pickle=False) as z:
        result = z['margins']
    with np.load(r.ROOT / 'roles.npz', allow_pickle=False) as z:
        select = z['select']
    values = issued(result, source, select)
    rules, scores, arrays = legal.decisions(keep, prev, values)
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
        inner_reference=14880,
        objective_replicates=3,
        primary=CHOICE,
        one_bank=PLUS,
        contrast=list(CONTRAST),
        conditional=BOTH,
        validation_labels=cfg.sig(D.validation()),
        bank_choice=cfg.sig(select),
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
