"""Fit aligned and shifted corrections on disjoint held receptor calibration groups."""

import argparse
import os
import time
import numpy as np
import lightgbm as lgb
from threadpoolctl import threadpool_limits
import guard_source22 as h
import guard_fields22 as f

cfg, tr, n, v = h.cfg, h.tr, h.n, h.v
ROOT = h.ROOT
LIMIT = 2560
STEPS = 72
PLANS = 8
SHAPES = (len(f.ARMS), len(h.START))
COMMON = dict(
    objective='binary',
    learning_rate=0.035,
    num_leaves=7,
    max_depth=5,
    min_data_in_leaf=65,
    lambda_l1=0.01,
    lambda_l2=5.0,
    feature_fraction=0.75,
    bagging_fraction=0.85,
    bagging_freq=1,
    max_bin=63,
    num_threads=1,
    deterministic=True,
    force_col_wise=True,
    device_type='cpu',
    verbosity=-1,
    metric='None',
    boost_from_average=False,
)


def source():
    return dict(
        method=cfg.sha(cfg.HERE / 'guard_train22.py'),
        fields=cfg.sha(cfg.HERE / 'guard_fields22.py'),
        input=cfg.sha(ROOT / 'input.json'),
        evidence=h.sources(),
        steps=STEPS,
        limit=LIMIT,
        versions=dict(numpy=np.__version__, lightgbm=lgb.__version__),
        common=COMMON,
        starts=list(h.START),
        arms=list(f.ARMS),
    )


def selections(pack, side, i, j):
    t = pack['t']
    outer = pack[side][t]
    groups = pack['calibration'][t]
    candidates = np.flatnonzero((outer[:tr] == i) & (groups[:tr] != j))
    query = np.flatnonzero((outer[tr:] == i) & (groups[tr:] == j)) + tr
    base = np.flatnonzero(outer[:tr] != i)
    assert len(candidates) >= LIMIT and np.any(query < tr + v) and np.any(query >= tr + v)
    for a, b in ((candidates, query), (candidates, base), (base, query)):
        assert not np.intersect1d(t[a], t[b]).size
    draws = np.stack(
        [np.sort(np.random.default_rng([seed, h.GROUP_SEED, i, j]).permutation(candidates)[:LIMIT]) for seed in h.START]
    )
    assert all(len(np.unique(draw)) == LIMIT for draw in draws)
    evidence = dict(
        direction=side,
        outer=i,
        partition=j,
        base=len(base),
        candidates=len(candidates),
        held_receptors=len(np.unique(t[query])),
        validation=int(np.sum(query < tr + v)),
        assessment=int(np.sum(query >= tr + v)),
        eligible_digest=cfg.sig(candidates),
        matching=cfg.sig(draws),
        application=cfg.sig(query),
    )
    return draws, query, evidence


def estimate(x, offset, y, train, q, seed):
    assert len(train) == LIMIT and train.max() < tr <= q.min()
    bank = lgb.Dataset(x[train], label=y[train], init_score=offset[train], free_raw_data=True)
    model = lgb.train(dict(COMMON, seed=seed), bank, num_boost_round=STEPS)
    assert model.current_iteration() == STEPS
    pred = model.predict(x[q], raw_score=True, num_threads=1)
    return pred, np.frombuffer(model.model_to_string().encode(), dtype='u1')


def parameters(raw, x, q, expected):
    copy = lgb.Booster(model_str=raw.tobytes().decode())
    assert copy.current_iteration() == STEPS and copy.num_feature() == x.shape[1]
    np.testing.assert_array_equal(copy.predict(x[q], raw_score=True, num_threads=1), expected)


def run_cell(pack, side, i, j, matrices, offset, header, route=ROOT):
    stem = route / 'fits' / f'{side}_{i}_{j}'
    location = stem.with_suffix('.npz')
    receipt = stem.with_suffix('.json')
    draws, q, evidence = selections(pack, side, i, j)
    design = dict(header=header, evidence=evidence)
    if not receipt.exists():
        data = {}
        values = np.full((*SHAPES, len(q)), np.nan)
        for k, arm in enumerate(f.ARMS):
            for r, (seed, train) in enumerate(zip(h.START, draws, strict=True)):
                pred, raw = estimate(matrices[arm], offset, pack['y'], train, q, seed)
                data[arm + '_' + str(seed)] = raw
                values[k, r] = pred
        assert np.isfinite(values).all()
        cfg.save(location, dict(values=values, query=q, **data))
        cfg.save(
            receipt,
            dict(
                design,
                models={k: cfg.sig(t) for k, t in data.items()},
                predictions=cfg.sig(values),
                sha256=cfg.sha(location),
            ),
        )
    saved = cfg.load(receipt)
    assert saved['header'] == header and saved['evidence'] == evidence and saved['sha256'] == cfg.sha(location)
    with np.load(location, allow_pickle=False) as z:
        np.testing.assert_array_equal(z['query'], q)
        result = z['values']
        assert result.shape == (*SHAPES, len(q)) and cfg.sig(result) == saved['predictions']
        for k, arm in enumerate(f.ARMS):
            for r, seed in enumerate(h.START):
                name = arm + '_' + str(seed)
                raw = z[name]
                assert cfg.sig(raw) == saved['models'][name]
                parameters(raw, matrices[arm], q, result[k, r])
    return q, result, dict(evidence=evidence, seal=cfg.sha(receipt), fits=saved['sha256'], models=saved['models'])


def build():
    assert __debug__ and 'F5_REVIEW' not in os.environ and not (ROOT / 'locked').exists()
    pack = h.load()
    card = source()
    started = time.monotonic()
    arrays = {}
    references = {}
    keys = None
    for side in h.SOURCES:
        base, panels, names, _ = f.derive(pack[side + '_margins'], pack[side + '_signals'])
        if keys is None:
            keys = names
        assert keys == names
        overall = np.full((*SHAPES, n + v), np.nan)
        for i in range(5):
            for j in range(PLANS):
                header = dict(
                    card, keys=names, matrices={k: cfg.sig(x) for k, x in panels.items()}, offset=cfg.sig(base)
                )
                q, received, meta = run_cell(pack, side, i, j, panels, base, header)
                references[f'{side}_{i}_{j}'] = meta
                assert np.isnan(overall[:, :, q - tr]).all()
                overall[:, :, q - tr] = received
            print(side, i, len(references) * 12, 'models verified', round(time.monotonic() - started, 3), flush=True)
        assert np.isfinite(overall).all()
        arrays[side] = overall
    assert source() == card and len(references) == 80
    cfg.save(ROOT / 'models.npz', arrays)
    cfg.save(
        ROOT / 'receipt.json',
        dict(
            source=source(),
            keys=keys,
            references=references,
            labels=tr,
            assessment=False,
            fits=len(references) * 12,
            vectors={k: cfg.sig(v) for k, v in arrays.items()},
            sha256=cfg.sha(ROOT / 'models.npz'),
        ),
    )
    print('Completed', len(references) * 12, cfg.sha(ROOT / 'receipt.json'))


def verified():
    pack = h.load()
    receipt = cfg.load(ROOT / 'receipt.json')
    assert receipt['source'] == source() and receipt['sha256'] == cfg.sha(ROOT / 'models.npz')
    assert receipt['labels'] == tr and not receipt['assessment'] and receipt['fits'] == 960
    with np.load(ROOT / 'models.npz', allow_pickle=False) as z:
        values = {k: z[k] for k in z.files}
    assert {k: cfg.sig(v) for k, v in values.items()} == receipt['vectors']
    for side in h.SOURCES:
        seen = np.zeros(n + v, 'i4')
        for i in range(5):
            for j in range(PLANS):
                draws, q, meta = selections(pack, side, i, j)
                tag = receipt['references'][f'{side}_{i}_{j}']
                assert meta == tag['evidence'] and len(tag['models']) == 12
                seen[q - tr] += 1
        assert (seen == 1).all()
    return pack, values


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    with threadpool_limits(1):
        if not args.verify:
            build()
        verified()
