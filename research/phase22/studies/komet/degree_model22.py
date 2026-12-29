"""Symmetric two-context graph features and matched AIGIS corrections."""

import numpy as np
import lightgbm as lgb
from scipy.special import expit

import degree_edges22 as e

c = e.c
SEEDS = (70517, 395441, 925891)
STEPS = 96
ARMS = ('reference', 'marginal', 'observed', 'paired', 'reassigned', 'distinct', 'dual', 'null', 'proper', 'graph')
POOLS = ('dual_lower', 'proper_lower', 'consensus')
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


def fields(base, geometry, method):
    assert method in ARMS
    assert geometry.shape == (len(base), 2, *e.SHAPE) and base.shape[1] == 38
    if method == 'reference':
        return base
    subset = {'marginal': (0,), 'observed': (1,), 'reassigned': (0, 2, 4), 'null': (0, 2, 4)}.get(method, (0, 1, 3))
    scopes = {'distinct': (1,), 'dual': (0, 1), 'null': (0, 1), 'proper': (0, 1), 'graph': (0, 1)}.get(method, (0,))
    z = np.take(np.take(geometry, scopes, axis=3), subset, axis=-1)
    u = z.reshape(len(z), 2, -1)
    # No role or order indicators.
    parts = [u.mean(1), abs(u[:, 0] - u[:, 1])]
    return np.column_stack(([] if method == 'graph' else [base]) + parts).astype('f', copy=False)


def offset(cautious, method):
    return np.zeros_like(cautious) if method == 'graph' else cautious


def brier_component(z, y):
    # Binary cross-entropy plus two times squared error in probability space.
    p = expit(z)
    v = p * (1 - p)
    error = p - y
    grad = error * (1 + 4 * v)
    hessian = v * (1 + 4 * v + np.maximum(4 * error * (1 - 2 * p), 0))
    return grad, hessian.clip(min=1e-9)


def proper(margin, dataset):
    return brier_component(margin, dataset.get_label())


def fit(x, y, start, z, method, seed):
    s = offset(start, method)
    data = lgb.Dataset(x, label=y, init_score=s, free_raw_data=True)
    options = {**SETTINGS, 'seed': seed}
    if method == 'proper':
        options['objective'] = proper
    model = lgb.train(options, data, num_boost_round=STEPS)
    assert model.current_iteration() == STEPS
    delta = model.predict(z, raw_score=True, num_threads=1)
    state = np.frombuffer(model.model_to_string().encode(), dtype='u1')
    assert delta.shape == (len(z),) and np.isfinite(delta).all()
    return delta, state


def reload(state, z, margin):
    model = lgb.Booster(model_str=state.tobytes().decode())
    assert model.current_iteration() == STEPS and model.num_feature() == z.shape[1]
    np.testing.assert_array_equal(model.predict(z, raw_score=True, num_threads=1), margin)


def marginalize(margins, method, base, w, n):
    value = margins.mean(0) + offset(base, method)
    contexts = value.reshape(len(w), n)
    central = w @ contexts
    spread = np.sqrt(w @ np.square(contexts - central[None, :]))
    result = {method: w @ expit(contexts)}
    if method in ('dual', 'proper'):
        result[method + '_lower'] = expit(central - spread)
    return result
