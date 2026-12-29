"""Construct identical correction feature spaces and train on disjoint biological omissions."""

import argparse
from pathlib import Path
import sys
import os
import time
import numpy as np

import km_sources22 as c

SUPPORT = Path(os.environ.get('F5_SUPPORT_CODE', c.HERE.parent / 'support')).resolve()
sys.path.insert(0, str(SUPPORT))
import locks_repeat22 as old
from scipy.special import expit

h, f, D, fit = old.h, old.f, old.D, old.fit
train = fit.previous
TR, V, N = c.TRAIN, c.VALID, c.ASSESS
OPTIONS = ('specific', 'ranking', 'komet')
ROOT = Path(os.environ.get('F5_KM', D.binding('cache').parent / 'km_held')).resolve()
assert __debug__ and ROOT.is_dir() and not ROOT.is_relative_to(c.HERE)
LOSSES = ('mean', 'conservative', 'outer', 'full', 'half')
KNOBS = (1, 2, 3)


def sources():
    return dict(
        manifest=c.digest(c.HERE / 'PARTITION.md'),
        module=c.digest(c.HERE / 'controls_km22.py'),
        parent=fit.source(),
        codes=old.source(),
        prior=c.digest(fit.ROOT / 'receipt.json'),
        partitions=list(KNOBS),
        samples=train.LIMIT,
        calibration_count=27,
    )


def previous():
    card = c.read(old.FOLDER / 'lock.json')
    assert not card['reviewed'] and c.digest(old.FOLDER / 'choices.npz') == card['out']
    assert card['source'] == old.source()
    pack, correction = fit.verified()
    with np.load(old.FOLDER / 'choices.npz', allow_pickle=False) as f0:
        values = {k: f0[k] for k in f0.files}
    assert card['vectors'] == {k: c.vector(x) for k, x in values.items()}
    for side in h.SOURCES:
        plain = pack[side + '_margins']
        base = (plain.mean((1, 2)) - plain.std((1, 2))).min(0)[TR:]
        full = correction[side][1:, 1:].mean(2).mean((0, 1))
        for scale, key in [(1.0, 'full'), (0.5, 'half')]:
            m = side + '_both_' + key
            np.testing.assert_array_equal(values['scores'][:, card['methods'].index(m)], expit(base + scale * full))
    return pack, card, values


def features(val):
    assert val.shape == (6, 3, c.SIZE) and np.isfinite(val).all() and val.dtype == np.float64
    doubled = np.stack([val, val])
    inputs = np.zeros((c.SIZE, 4, 5), 'f')
    score = f.summary(doubled, inputs)[0]
    offset = val.mean((0, 1)) - val.std((0, 1))
    np.testing.assert_array_equal(score['margin'], offset)
    x = np.column_stack(list(score.values())).astype('f')
    assert x.shape == (c.SIZE, 29)
    assert np.all(x[:, 3] == 0)
    return x, offset, list(score)


def raw_scores(pack, name):
    assert name in OPTIONS
    if name == 'komet':
        import margins_km22 as bridge

        models, receipt = bridge.load(pack)
        return models, receipt
    i = OPTIONS.index(name)
    assert name == h.OBJECTIVES[i]
    return {who: pack[who + '_margins'][i] for who in h.SOURCES}, c.digest(h.ROOT / 'input.json')


def key(pack, name):
    margins, digest = raw_scores(pack, name)
    design = dict(branch=name, method=sources(), evidence=digest, scores={k: c.vector(v) for k, v in margins.items()})
    return margins, design


def stage(pack, name, design, x, offset, side, r, i, j, groups, folds, folder):
    token = f'{side}_{r}_{i}_{j}'
    q, draws, info = fit.selection(groups[r], pack[side], pack['t'], r, i, j)
    assert folds[token]['choice'] == info
    model = folder / 'fits' / (token + '.npz')
    card = model.with_suffix('.json')
    ident = dict(
        plan=c.vector(np.frombuffer(str(sorted(design['scores'].items())).encode(), dtype='u1')),
        design=c.digest(folder / 'design.json'),
        choice=info,
        arm=side,
        ref=token,
    )
    if not card.exists():
        values = np.full((len(KNOBS), 3, len(q)), np.nan)
        archive = {}
        for pos, step in enumerate(KNOBS):
            for rep, (seed, rows) in enumerate(zip(train.h.START, draws, strict=True)):
                learner = seed + step * fit.STEP
                forecast, state = train.estimate(x, offset, pack['y'], rows, q, learner)
                values[pos, rep] = forecast
                archive['fit_' + str(learner)] = state
        assert np.isfinite(values).all()
        h.cfg.save(model, dict(values=values, **archive))
        h.cfg.save(
            card,
            dict(
                **ident,
                sha256=c.digest(model),
                models={k: c.vector(v) for k, v in archive.items()},
                corrections=c.vector(values),
            ),
        )
    check = c.read(card)
    assert all(check[k] == value for k, value in ident.items()) and check['sha256'] == c.digest(model)
    with np.load(model, allow_pickle=False) as z:
        delta = z['values']
        assert c.vector(delta) == check['corrections']
        for pos, step in enumerate(KNOBS):
            for rep, seed in enumerate(train.h.START):
                learner = seed + step * fit.STEP
                term = 'fit_' + str(learner)
                state = z[term]
                assert c.vector(state) == check['models'][term]
                train.parameters(state, x, q, delta[pos, rep])
    return q, delta, dict(choice=info, weights=check['models'], sha256=check['sha256'], receipt=c.digest(card))


def process(name):
    assert 'F5_REVIEW' not in os.environ
    target = ROOT / 'calibrationA' / name
    assert not (ROOT / 'locked').exists()
    start = time.monotonic()
    pack, prior, base = previous()
    margins, design = key(pack, name)
    folds = c.read(fit.ROOT / 'receipt.json')['records']
    groups = fit.partitions(pack)
    file = target / 'design.json'
    if not file.exists():
        h.cfg.save(file, design)
    assert c.read(file) == design
    payload = {}
    ledger = {}
    for direction in ('B', 'A'):
        x, offset, names = features(margins[direction])
        assert names == c.read(h.ROOT / 'receipt.json')['keys']['scores']
        out = np.full((3, 3, 3, V + N), np.nan)
        for block, r in enumerate(KNOBS):
            for i in range(5):
                for j in range(8):
                    q, predictions, record = stage(
                        pack, name, design, x, offset, direction, r, i, j, groups, folds, target
                    )
                    ledger[f'{direction}_{r}_{i}_{j}'] = record
                    assert np.isnan(out[block][:, :, q - TR]).all()
                    out[block][:, :, q - TR] = predictions
            print(name, direction, r, len(ledger) * 9, 'reloaded', round(time.monotonic() - start, 2), flush=True)
        assert np.isfinite(out).all()
        payload[direction] = out
    assert len(ledger) == 240 and design == key(pack, name)[1]
    output = target / 'corrections.npz'
    if not output.exists():
        h.cfg.save(output, payload)
    with np.load(output, allow_pickle=False) as z:
        for k, v in payload.items():
            np.testing.assert_array_equal(v, z[k])
    receipt = target / 'receipt.json'
    data = dict(
        models=2160,
        outcomes=TR,
        reviewed=False,
        inputs=c.digest(file),
        sha256=c.digest(output),
        records=ledger,
        vectors={k: c.vector(z) for k, z in payload.items()},
    )
    if not receipt.exists():
        h.cfg.save(receipt, data)
    assert c.read(receipt) == data
    print(name, c.digest(receipt), flush=True)


def predictions(margins, residual):
    offset = margins.mean((0, 1)) - margins.std((0, 1))
    delta = residual.mean(2).mean((0, 1))
    return dict(
        mean=margins.mean((0, 1))[TR:],
        conservative=expit(offset[TR:]),
        outer=margins[5].mean(0)[TR:],
        full=expit(offset[TR:] + delta),
        half=expit(offset[TR:] + 0.5 * delta),
    )


def verified(pack, name):
    target = ROOT / 'calibrationA' / name
    design = c.read(target / 'design.json')
    margins, pointer = key(pack, name)
    assert design == pointer
    receipt = c.read(target / 'receipt.json')
    assert receipt['models'] == 2160 and receipt['outcomes'] == TR and not receipt['reviewed']
    assert receipt['inputs'] == c.digest(target / 'design.json') and receipt['sha256'] == c.digest(
        target / 'corrections.npz'
    )
    assert len(receipt['records']) == 240
    folds = c.read(fit.ROOT / 'receipt.json')['records']
    groups = fit.partitions(pack)
    for direction in h.SOURCES:
        for r in KNOBS:
            covered = np.zeros(V + N, 'i4')
            for i in range(5):
                for j in range(8):
                    q, draws, info = fit.selection(groups[r], pack[direction], pack['t'], r, i, j)
                    key0 = f'{direction}_{r}_{i}_{j}'
                    test = receipt['records'][key0]
                    assert test['choice'] == folds[key0]['choice'] == info and len(test['weights']) == 9
                    covered[q - TR] += 1
            assert np.all(covered == 1)
    with np.load(target / 'corrections.npz', allow_pickle=False) as z:
        pred = {k: z[k] for k in z.files}
    assert receipt['vectors'] == {k: c.vector(q) for k, q in pred.items()}
    result = {}
    for side in ('B', 'A'):
        current = predictions(margins[side], pred[side])
        assert tuple(current) == LOSSES
        result.update({side + '_' + name + '_' + k: v for k, v in current.items()})
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('names', choices=OPTIONS, nargs='+')
    p.add_argument('--verify', action='store_true')
    args = p.parse_args()
    with train.threadpool_limits(1):
        for tag in args.names:
            if not args.verify:
                process(tag)
            assert len(verified(h.load(), tag)) == 10
