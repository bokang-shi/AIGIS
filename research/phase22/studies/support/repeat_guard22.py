"""Cross calibration grouping and boosting seed changes, holding legal forecast banks constant."""

import os
import time
import argparse
import numpy as np

import guard_train22 as previous

h = previous.h
f = previous.f
cfg, D = h.cfg, h.D
tr, n, v = h.tr, h.n, h.v
LIMIT = previous.LIMIT
STEP = 100003
M = 4
ROOT = h.ROOT.parent / 'guardRepeatA'


def source():
    return dict(
        protocol=cfg.sha(cfg.HERE / 'REPEAT.md'),
        code=cfg.sha(cfg.HERE / 'repeat_guard22.py'),
        parent=cfg.sha(h.ROOT / 'receipt.json'),
        base=previous.source(),
        limit=LIMIT,
        grouping=[h.GROUP_SEED + STEP * i for i in range(M)],
        starts=[[seed + STEP * j for seed in h.START] for j in range(M)],
    )


def partitions(pack):
    with np.load(D.check('core', 'protein.npz'), allow_pickle=False) as z:
        seq = z['seq']
        splits = np.stack(
            [(h.prior.foundation.assign(seq, h.GROUP_SEED + r * STEP) % 8).astype('i4') for r in range(M)]
        )
    np.testing.assert_array_equal(splits[0], pack['calibration'])
    return splits


def selection(group, outer, t, r, i, j):
    index = outer[t]
    folds = group[t]
    eligible = np.flatnonzero((index[:tr] == i) & (folds[:tr] != j))
    q = np.flatnonzero((index[tr:] == i) & (folds[tr:] == j)) + tr
    assert len(eligible) >= LIMIT and (q >= tr + v).any() and (q < tr + v).any()
    assert not np.intersect1d(t[q], t[eligible]).size
    draws = np.stack(
        [
            np.sort(np.random.default_rng([seed, h.GROUP_SEED + r * STEP, i, j]).permutation(eligible)[:LIMIT])
            for seed in h.START
        ]
    )
    assert draws.shape == (3, LIMIT)
    return (
        q,
        draws,
        dict(
            grouping=r,
            outer=i,
            subgroup=j,
            available=len(eligible),
            calibration=cfg.sig(draws),
            receiving=cfg.sig(q),
            validation=int(np.sum(q < tr + v)),
            assessment=int(np.sum(q >= tr + v)),
        ),
    )


def fit_one(pack, who, r, i, j, q, draws, identity, base, x, prior, desc):
    location = ROOT / 'fits' / f'{who}_{r}_{i}_{j}.npz'
    certificate = location.with_suffix('.json')
    if not certificate.exists():
        raw = {}
        result = np.full((M, 3, len(q)), np.nan)
        for c, seeds in enumerate(desc['starts']):
            for slot, (seed, example) in enumerate(zip(seeds, draws, strict=True)):
                pred, model = previous.estimate(x, base, pack['y'], example, q, seed)
                raw['model_' + str(seed)] = model
                result[c, slot] = pred
        assert np.isfinite(result).all()
        cfg.save(location, dict(query=q, predicted=result, **raw))
        cfg.save(
            certificate,
            dict(
                metadata=desc,
                choice=identity,
                role=who,
                sha256=cfg.sha(location),
                models={k: cfg.sig(a) for k, a in raw.items()},
                expected=cfg.sig(result),
            ),
        )
    card = cfg.load(certificate)
    assert card['metadata'] == desc and card['choice'] == identity and card['role'] == who
    assert card['sha256'] == cfg.sha(location)
    with np.load(location, allow_pickle=False) as z:
        np.testing.assert_array_equal(z['query'], q)
        choices = z['predicted']
        assert cfg.sig(choices) == card['expected']
        for c, seeds in enumerate(desc['starts']):
            for p, seed in enumerate(seeds):
                name = 'model_' + str(seed)
                model = z[name]
                assert cfg.sig(model) == card['models'][name]
                previous.parameters(model, x, q, choices[c, p])
    if r == 0:
        np.testing.assert_array_equal(choices[0], prior[:, q - tr])
    return choices, dict(choice=identity, receipt=cfg.sha(certificate), models=card['models'], sha256=card['sha256'])


def build():
    assert __debug__ and 'F5_REVIEW' not in os.environ and not (ROOT / 'locked').exists()
    pack, previous_values = previous.verified()
    groups = partitions(pack)
    start = time.monotonic()
    fits = {}
    output = {}
    desc = source()
    for side in ('B', 'A'):
        base, features, keys, _ = f.derive(pack[side + '_margins'], pack[side + '_signals'])
        x = features['scores']
        assert len(keys['scores']) == 29
        del features
        seen = np.full((M, M, 3, v + n), np.nan)
        earlier = previous_values[side][0]
        for r, fold in enumerate(groups):
            for i in range(5):
                for j in range(8):
                    q, draws, info = selection(fold, pack[side], pack['t'], r, i, j)
                    if not r:
                        orig, ask, meta = previous.selections(pack, side, i, j)
                        np.testing.assert_array_equal(orig, draws)
                        np.testing.assert_array_equal(ask, q)
                    part, record = fit_one(pack, side, r, i, j, q, draws, info, base, x, earlier, desc)
                    assert np.isnan(seen[r][:, :, q - tr]).all()
                    seen[r][:, :, q - tr] = part
                    fits[f'{side}_{r}_{i}_{j}'] = record
                print(side, r, i, len(fits) * 12, 'verified', round(time.monotonic() - start, 2), flush=True)
        assert np.isfinite(seen).all()
        np.testing.assert_array_equal(seen[0, 0], earlier)
        output[side] = seen
    assert len(fits) == 320 and desc == source()
    cfg.save(ROOT / 'models.npz', output)
    cfg.save(
        ROOT / 'receipt.json',
        dict(
            witness=desc,
            records=fits,
            models=len(fits) * 12,
            labels=tr,
            review=False,
            groups=cfg.sig(groups),
            vectors={k: cfg.sig(v) for k, v in output.items()},
            sha256=cfg.sha(ROOT / 'models.npz'),
        ),
    )
    print('Completed', len(fits) * 12, cfg.sha(ROOT / 'receipt.json'))


def verified():
    pack, original = previous.verified()
    groups = partitions(pack)
    entry = cfg.load(ROOT / 'receipt.json')
    assert entry['witness'] == source() and entry['groups'] == cfg.sig(groups) and not entry['review']
    assert entry['models'] == 3840 and entry['labels'] == tr and entry['sha256'] == cfg.sha(ROOT / 'models.npz')
    with np.load(ROOT / 'models.npz', allow_pickle=False) as z:
        result = {k: z[k] for k in z.files}
    assert entry['vectors'] == {k: cfg.sig(v) for k, v in result.items()}
    for side in h.SOURCES:
        np.testing.assert_array_equal(result[side][0, 0], original[side][0])
        for r, fold in enumerate(groups):
            seen = np.zeros(v + n, 'i4')
            for i in range(5):
                for j in range(8):
                    q, draws, info = selection(fold, pack[side], pack['t'], r, i, j)
                    tag = entry['records'][f'{side}_{r}_{i}_{j}']
                    assert info == tag['choice'] and len(tag['models']) == 12
                    seen[q - tr] += 1
            assert (seen == 1).all()
    return pack, result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    with previous.threadpool_limits(1):
        if not args.verify:
            build()
        verified()
