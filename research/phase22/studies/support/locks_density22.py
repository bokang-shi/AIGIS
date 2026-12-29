"""Exact F5 matched thresholds for dual representations and the training-only calibration probe."""

import os
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

import density_packet22 as cfg
import get_density22 as r
import locks_support22 as legal

D = cfg.data
old = legal.old
TR, VA, TE = cfg.TR, cfg.VA, cfg.TE
FOLDER = r.REPORT / 'locked'
FIXED = 256
ORDER = 69277
CHOICE = 'dual_lower'
PLUS = 'transfer_lower'
BOTH = 'complete_lower'
PRIOR = legal.PRIOR
CONTRAST = ('density_mean', 'direct_mean')
CALIBRATE = (*CONTRAST, CHOICE, PLUS, BOTH)


def code():
    names = ['get_density22.py', 'locks_density22.py', 'get_support22.py', 'locks_support22.py']
    return dict(
        local={name: cfg.sha(cfg.HERE / name) for name in names},
        previous=legal.REFERENCE,
        bank=legal.BANK,
        earlier=old.code(),
        sources=cfg.sources(),
        receipt=cfg.sha(r.ROOT / 'receipt.json'),
        bindings=cfg.sha(r.local.BINDINGS),
        margins=cfg.sha(r.ROOT / 'models.npz'),
    )


def logits(x, z):
    dual, prior = [v.astype('d') for v in (x, z)]
    assert dual.shape == (2, 3, cfg.ALL) and prior.shape == dual.shape
    a, b = [v.mean(1) for v in (dual, prior)]
    ca, cb = [v.mean(1) - v.std(1) for v in (dual, prior)]
    return dict(
        direct_mean=a[0],
        density_mean=a[1],
        direct_lower=ca[0],
        density_lower=ca[1],
        dual_mean=a.mean(0),
        dual_min=a.min(0),
        dual_lower=ca.min(0),
        transfer_mean=0.5 * (a[1] + b[1]),
        transfer_lower=np.minimum(ca[1], cb[1]),
        complete_mean=0.5 * (a.mean(0) + b.mean(0)),
        complete_lower=0.5 * (ca.min(0) + cb.min(0)),
    )


def subsets(raw):
    t = raw.t
    assigned = raw.group[t]
    for i in range(cfg.BLOCKS):
        bank = np.flatnonzero(assigned == i)
        available = bank[bank < TR]
        assert len(available) == 775
        candidates = np.random.default_rng(ORDER + i).permutation(available)
        known = np.unique(t[available])
        same = bank[np.isin(t[bank], known)]
        new = bank[~np.isin(t[bank], known)]
        if len(new):
            yield i, candidates[:FIXED], new
        for target in known:
            compatible = candidates[t[candidates] != target]
            assert len(compatible) >= FIXED
            yield i, compatible[:FIXED], same[t[same] == target]


def calibrated(values, raw):
    adjusted = {item: np.full((cfg.ALL, 2), np.nan) for item in CALIBRATE}
    records = [[] for _ in range(cfg.BLOCKS)]
    hits = np.zeros(cfg.ALL, 'i4')
    for fold, source, target in subsets(raw):
        assert len(source) == FIXED and len(target) > 0 and source.max() < TR
        assert not np.intersect1d(raw.t[source], raw.t[target]).size
        assert np.all(raw.group[raw.t[np.r_[source, target]]] == fold)
        assert 0 < raw.y[source].sum() < FIXED
        hits[target] += 1
        records[fold].append((len(target), int(raw.y[source].sum()), len(np.unique(raw.t[source]))))
        for key, out in adjusted.items():
            central, lower = old.logistic(values[key][source], raw.y[source], values[key][target], raw.t[source])
            out[target] = np.column_stack([central, lower])
    assert (hits == 1).all()
    output = {}
    for name, x in adjusted.items():
        assert np.isfinite(x).all() and x.min() >= 0 and x.max() <= 1 and np.all(x[:, 1] <= x[:, 0])
        output.update({name + '_cal': x[:, 0], name + '_guard': x[:, 1]})
    rows = []
    for i, r0 in enumerate(records):
        r = np.array(r0)
        rows.append(
            dict(
                fold=i,
                groups=len(r),
                applied=int(r[:, 0].sum()),
                calibration=FIXED,
                min_reports=int(r[:, 1].min()),
                min_nonreports=int(FIXED - r[:, 1].max()),
                min_proteins=int(r[:, 2].min()),
                max_proteins=int(r[:, 2].max()),
            )
        )
    assert sum(v['applied'] for v in rows) == cfg.ALL
    return output, rows


def build():
    r.verify()
    keep, prev, baseline = legal.earlier()
    raw = cfg.packet(r.INPUT)
    with np.load(r.ROOT / 'models.npz', allow_pickle=False) as z:
        x = logits(z['margins'], baseline)
    calibrated_scores, rows = calibrated(x, raw)
    values = {**{k: expit(v) for k, v in x.items()}, **calibrated_scores}
    assert len(values) == 21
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
        objective_replicates=3,
        primary=CHOICE,
        hybrid=PLUS,
        contrast=list(CONTRAST),
        complement=BOTH,
        validation_labels=cfg.sig(D.validation()),
        calibration=rows,
        calibrated_base=list(CALIBRATE),
        calibration_rows=FIXED,
        order=ORDER,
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
