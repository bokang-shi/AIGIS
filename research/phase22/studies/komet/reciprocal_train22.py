"""Fit and audit the AIGIS-only reciprocal calibration from the frozen protein omissions."""

import argparse
import os
import time

import lightgbm as lgb
import numpy as np
from scipy.special import expit

import reciprocal_fields22 as f
from reciprocal_loss22 import Objective

c, D, T, V, N = f.c, f.D, f.T, f.V, f.N
ROOT = f.ROOT
SEEDS = (70517, 395441, 925891)
STEPS = 96
SETTINGS = dict(
    objective='binary',
    metric='None',
    boost_from_average=False,
    deterministic=True,
    force_col_wise=True,
    num_threads=1,
    device_type='cpu',
    verbosity=-1,
    num_leaves=12,
    max_depth=6,
    min_data_in_leaf=90,
    learning_rate=0.04,
    lambda_l1=0.01,
    lambda_l2=6.0,
    feature_fraction=0.8,
    bagging_fraction=0.88,
    bagging_freq=1,
    max_bin=95,
)


def source():
    return dict(
        files={
            name: c.digest(c.HERE / name)
            for name in ('RECIPROCAL.md', 'reciprocal_fields22.py', 'reciprocal_train22.py', 'reciprocal_loss22.py')
        },
        inputs=c.digest(f.h.ROOT / 'input.json'),
        raw=c.digest(f.h.ROOT / 'input.npz'),
        mask=f.CUT,
        starts=list(SEEDS),
        steps=STEPS,
        settings=SETTINGS,
        numpy=np.__version__,
        lightgbm=lgb.__version__,
        reviewed=False,
        training=T,
    )


def fit(z, s, m, g, y, X, offset, method, seed):
    assert len(z) == len(m) == len(s) == len(g) == len(y)
    data = lgb.Dataset(z, label=y, init_score=s, free_raw_data=True)
    config = {**SETTINGS, 'seed': seed}
    if method in ('rank', 'tail'):
        config['objective'] = Objective(method, y, m, g)
    model = lgb.train(config, data, num_boost_round=STEPS)
    assert model.current_iteration() == STEPS
    delta = model.predict(X, raw_score=True, num_threads=1)
    serialized = np.frombuffer(model.model_to_string().encode(), dtype='u1')
    assert np.isfinite(delta).all() and delta.shape == offset.shape
    return delta, serialized


def reload(state, X, margin):
    model = lgb.Booster(model_str=state.tobytes().decode())
    assert model.current_iteration() == STEPS and model.num_feature() == X.shape[1]
    np.testing.assert_array_equal(model.predict(X, raw_score=True, num_threads=1), margin)


def result(test, weights, n, change):
    # One average logit correction per context, then integrate over the same
    # weights as its donors. Changing the method cannot change these weights.
    assert change.shape == (len(SEEDS), len(weights) * n)
    pred = expit(test['cautious'] + change.mean(0))
    return weights @ pred.reshape(len(weights), n)


def cell(p, groups, i, j, design, folder=ROOT):
    train, test, rows, q, w, proof = f.context(p, groups, i, j)
    n = len(q)
    ledger = {}
    forecasts = {tag: w @ test[tag].reshape(len(w), n) for tag in f.UNFIT}
    features = {k: c.vector(values) for k, values in train.items() if k != 'fields'}
    proposals = {k: c.vector(values) for k, values in test.items() if k != 'fields'}
    for method in f.ARMS:
        field = method if method in ('scores', 'shuffled') else 'support'
        x, z = train[field], test[field]
        state = folder / 'fits' / f'{i}_{j}_{method}.npz'
        marker = state.with_suffix('.json')
        receipt = dict(
            design=c.digest(folder / 'design.json'),
            receiver=[i, j],
            method=method,
            features=features,
            proposals=proposals,
            proof=proof,
            columns=train['fields'][: x.shape[1]],
            weights=w.tolist(),
        )
        if not marker.exists():
            margins = np.full((len(SEEDS), len(z)), np.nan)
            payload = {}
            for b, seed in enumerate(SEEDS):
                margins[b], payload['learner_' + str(seed)] = fit(
                    x, train['cautious'], p['t'][rows], p['g'][rows], p['y'][rows], z, test['cautious'], method, seed
                )
            c.save(state, dict(margins=margins, **payload))
            with np.load(state, allow_pickle=False) as data:
                for b, seed in enumerate(SEEDS):
                    reload(data['learner_' + str(seed)], z, margins[b])
                np.testing.assert_array_equal(margins, data['margins'])
            c.save(
                marker,
                dict(
                    **receipt,
                    archive=c.digest(state),
                    margins=c.vector(margins),
                    models={k: c.vector(v) for k, v in payload.items()},
                ),
            )
        old = c.read(marker)
        assert all(old[k] == v for k, v in receipt.items()) and old['archive'] == c.digest(state)
        with np.load(state, allow_pickle=False) as z0:
            assert len(old['models']) == len(SEEDS) and c.vector(z0['margins']) == old['margins']
            for name, digest in old['models'].items():
                assert c.vector(z0[name]) == digest
            forecasts[method] = result(test, w, n, z0['margins'])
        ledger[method] = dict(record=c.digest(marker), archive=old['archive'], models=old['models'])
    assert set(forecasts) == set(f.UNFIT + f.ARMS)
    forecasts['ensemble'] = np.mean([forecasts[k] for k in ('support', 'rank', 'tail')], 0)
    forecasts['lower'] = np.minimum(forecasts['rank'], forecasts['tail'])
    assert design == c.read(folder / 'design.json')
    summary = dict(
        features=features,
        proposals=proposals,
        fields=train['fields'],
        weights=w.tolist(),
        proof=proof,
        output={k: c.vector(v) for k, v in forecasts.items()},
        models=ledger,
    )
    return q, forecasts, summary


def run():
    assert __debug__ and 'F5_REVIEW' not in os.environ and not (ROOT / 'locked').exists()
    start = time.monotonic()
    p = f.packet()
    groups = f.partitions(p)
    header = ROOT / 'design.json'
    decision = source()
    if not header.exists():
        c.save(header, decision)
    assert c.read(header) == decision
    predictions = {k: np.full(V + N, np.nan) for k in f.UNFIT + f.ARMS + f.COMBINED}
    evidence = {}
    total = 0
    for i, j in groups:
        q, issued, record = cell(p, groups, i, j, decision)
        for k, v in issued.items():
            assert np.isnan(predictions[k][q - T]).all()
            predictions[k][q - T] = v
        total += len(f.ARMS) * len(SEEDS)
        evidence[f'{i}{j}'] = record
        print(i, j, len(q), total, 'models in', round(time.monotonic() - start, 2), 's', flush=True)
    assert source() == decision and all(np.isfinite(v).all() for v in predictions.values())
    result_file = ROOT / 'predictions.npz'
    if not result_file.exists():
        c.save(result_file, predictions)
    with np.load(result_file, allow_pickle=False) as z:
        for name, values in predictions.items():
            np.testing.assert_array_equal(z[name], values)
    receipt = dict(
        header=c.digest(header),
        product=c.digest(result_file),
        columns=list(predictions),
        scores={k: c.vector(v) for k, v in predictions.items()},
        records=evidence,
        models=total,
        reviewed=False,
        training=T,
    )
    card = ROOT / 'receipt.json'
    if not card.exists():
        c.save(card, receipt)
    assert c.read(card) == receipt
    print('Verified', total, 'models and', len(predictions), 'score vectors', c.digest(card))


def verified():
    assert __debug__
    summary = c.read(ROOT / 'receipt.json')
    assert c.read(ROOT / 'design.json') == source() and summary['models'] == 375
    assert summary['header'] == c.digest(ROOT / 'design.json') and not summary['reviewed'] and summary['training'] == T
    assert summary['product'] == c.digest(ROOT / 'predictions.npz')
    with np.load(ROOT / 'predictions.npz', allow_pickle=False) as z:
        out = {k: z[k] for k in z.files}
    assert tuple(out) == f.UNFIT + f.ARMS + f.COMBINED
    assert {k: c.vector(v) for k, v in out.items()} == summary['scores']
    p = f.packet()
    groups = f.partitions(p)
    for i, j in groups:
        row = summary['records'][f'{i}{j}']
        x, q, eligible, w, weights, proof = f.context(p, groups, i, j)
        assert proof == row['proof'] and np.isclose(sum(row['weights']), 1.0)
        assert row['fields'] == x['fields'] and len(row['models']) == len(f.ARMS)
        for key, data in (('features', x), ('proposals', q)):
            assert row[key] == {k: c.vector(v) for k, v in data.items() if k != 'fields'}
        assert row['weights'] == weights.tolist() and len(eligible) == proof[0]['calibration_rows']
        assert row['output'] == {k: c.vector(v[w - T]) for k, v in out.items()}
        for tag in f.UNFIT:
            np.testing.assert_array_equal(out[tag][w - T], weights @ q[tag].reshape(len(weights), len(w)))
    return out


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--verify', action='store_true')
    with f.shared.train.threadpool_limits(1):
        if not cli.parse_args().verify:
            run()
        assert len(verified()) == 9
