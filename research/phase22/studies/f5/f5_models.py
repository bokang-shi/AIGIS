"""Reference, matched receptor interventions and the support average (180 trees)."""

import gc

import lightgbm as lgb
import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

import f5_channel
import f5_project
import f5_witness
from f5_data import (
    ALL,
    MATERIALS,
    SEEDS,
    TE,
    TR,
    VA,
    array_digest,
    check,
    digest,
    feature_bank,
    log,
    packet,
    require,
)

WITNESS = ('chemical', 'direct', 'distinct', 'aligned', 'rotated')
SUPPORT = ('specific', 'evidence', 'ranking')
HISTORICAL_STARTS = (411341, 520577, 770473, 868663, 954851)


def ranking_pairs(d, t, y):
    # BCE covers every label. The two conditional terms reward placing
    # reports above sampled non-reports at one fixed drug or protein.
    pairs = []
    weights = []
    for vec in (d, t):
        order = np.argsort(vec, kind='stable')
        starts = np.r_[0, np.flatnonzero(np.diff(vec[order])) + 1, len(vec)]
        for i, j in zip(starts[:-1], starts[1:]):
            if j - i < 2:
                continue
            ids = order[i:j]
            a = ids[y[ids] == 1]
            b = ids[y[ids] == 0]
            if len(a) * len(b) == 0:
                continue
            pairs.append(np.column_stack([np.repeat(a, len(b)), np.tile(b, len(a))]))
            # Equal weight per within-group pair, sublinear total by group size.
            weights.append(np.full(len(a) * len(b), np.sqrt(len(ids)) / (len(a) * len(b))))
    i, j = np.vstack(pairs).T
    w = np.concatenate(weights)
    w *= len(y) / (2 * w.sum())
    return i, j, w


def conditional(d, t, y):
    i, j, w = ranking_pairs(d, t, y)

    def objective(raw, model):
        p = expit(raw)
        prob = expit(raw[j] - raw[i])
        a = 0.8 * w * prob
        b = a * (1 - prob)
        grad = p - y + np.bincount(j, weights=a, minlength=len(y)) - np.bincount(i, weights=a, minlength=len(y))
        hess = p * (1 - p) + np.bincount(j, weights=b, minlength=len(y)) + np.bincount(i, weights=b, minlength=len(y))
        return grad, hess

    return objective


def controls(d):
    """Restore the archived scores. The two repeat controls use five starts each."""
    with np.load(check('core', 'komet/protein_frozen.npz'), allow_pickle=False) as pack:
        score = pack['score']
        require(score.shape == (3, VA + TE), 'unexpected Komet input')
        # Preserve the precision of the archived mean before converting to double.
        komet = score.mean(0).astype('d')
    with np.load(check('core', 'komet/protein_inputs.npz'), allow_pickle=False) as pack:
        require(pack['x'].any(1)[d[TR : TR + VA]].all(), 'Komet validation coverage')
    with np.load(check('core', 'head/protein/final.npz'), allow_pickle=False) as pack:
        archived = pack['adaptive'].astype('d')
    out = {'Komet': komet, 'AIGIS': archived}
    for arm in ('relation', 'drug_edges'):
        votes = [
            np.load(check('history', f'{arm}_{seed}/forecast.npy'), allow_pickle=False).astype('d')
            for seed in HISTORICAL_STARTS
        ]
        out['with_' + arm] = expit(0.5 * (np.mean(votes, axis=0) + logit(archived.clip(1.0e-5, 1.0 - 1.0e-5))))
    for key in ('Komet', 'AIGIS'):
        require(array_digest(out[key]) == MATERIALS['score_array_sha256'][key], 'reference drift in ' + key)
    return out


def columns(variant, names):
    """Keep the published field order, including the within-molecule baseline."""
    require(variant in WITNESS + SUPPORT, 'unknown model')
    selected = []
    for index, name in enumerate(names):
        if variant in WITNESS:
            direct = '_direct_' in name
            include = (
                name.startswith('chem_')
                or (name.startswith('rotated_') and variant == 'rotated')
                or (
                    name.startswith('aligned_')
                    and (
                        variant == 'aligned'
                        or (variant == 'direct' and direct)
                        or (variant == 'distinct' and not direct)
                    )
                )
            )
        else:
            projection = not name.startswith(('direct_', 'aliases_', 'joint', 'motif', 'semantic'))
            pair = any('_' + word in name for word in ('exact', 'close', 'broad', 'positive_profile', 'contrast'))
            receptor_only = (projection and not pair) or name.endswith('_target_mass')
            include = not projection if variant == 'evidence' else not receptor_only
        if include:
            selected.append(index)
    return selected


def fit_one(folder, variant, seed, matrix, names, d, t, y, weights):
    stem = f'{variant}_{seed}'
    pin = MATERIALS['original_fits'][stem]
    require(matrix.shape == (ALL, pin['width']) and len(names) == len(set(names)) == pin['width'], 'input column drift')
    params = dict(
        objective='binary',
        learning_rate=0.045,
        num_leaves=18,
        max_depth=7,
        min_data_in_leaf=48,
        lambda_l2=2.0,
        lambda_l1=0.01,
        feature_fraction=0.62,
        bagging_fraction=0.84,
        bagging_freq=1,
        max_bin=95,
        seed=seed,
        verbosity=-1,
        deterministic=True,
        force_col_wise=True,
        num_threads=3,
        device_type='cpu',
        metric='None',
    )
    if variant == 'ranking':
        params['objective'] = conditional(d[:TR], t[:TR], y)
    data = lgb.Dataset(matrix[:TR], label=y, weight=weights, feature_name=names, free_raw_data=True)
    learner = lgb.train(params, data, num_boost_round=300)
    require(learner.current_iteration() == 300, 'incomplete training')
    model = folder / (stem + '.txt')
    require(not model.exists(), 'model would be overwritten')
    learner.save_model(str(model))
    pred = learner.predict(matrix[TR:], num_iteration=180, raw_score=True, num_threads=3)
    replay = lgb.Booster(model_file=str(model))
    require(replay.feature_name() == names, 'model column order')
    np.testing.assert_allclose(
        replay.predict(matrix[TR : TR + 40], num_iteration=180, raw_score=True, num_threads=3),
        pred[:40],
        atol=1.0e-13,
        rtol=0.0,
    )
    require(pred.shape == (VA + TE,) and np.isfinite(pred).all(), 'invalid margin vector')
    if variant == 'chemical':
        # Repeated pairs for the same input drug must tie exactly in the held block.
        order = np.argsort(d[-TE:], kind='stable')
        same = np.diff(d[-TE:][order]) == 0
        require(same.any() and not np.any(np.diff(pred[-TE:][order])[same]), 'chemical score varies by receiver')
    info = dict(model_sha256=digest(model), raw180_sha256=array_digest(pred), width=len(names))
    info['same_model_text'] = info['model_sha256'] == pin['model_sha256']
    info['same_margin_array'] = info['raw180_sha256'] == pin['raw180_sha256']
    log(stem, info['width'], 'model', info['same_model_text'], 'scores', info['same_margin_array'])
    return pred, info


def train_group(folder, variants, fields, names, d, t, y, fits):
    scores = {}
    for variant in variants:
        keep = columns(variant, names)
        matrix = np.ascontiguousarray(fields[:, keep])
        keys = [names[k] for k in keep]
        weights = np.ones(TR)
        if variant == 'chemical':
            require(all(k.startswith('chem_') for k in keys), 'unexpected protein field in chemistry arm')
            order = np.argsort(d[-TE:], kind='stable')
            same = np.diff(d[-TE:][order]) == 0
            require(not np.any(np.diff(matrix[-TE:][order], axis=0)[same]), 'chemical features vary by receiver')
        if variant == 'specific':
            # Training labels only. Increase the cost of sampled non-reports near reported pairs.
            r = fields[:TR, names.index('direct_blend_pos_max')]
            q = fields[:TR, names.index('joint1_pos_peak')]
            hard = (y == 0) * np.clip((np.maximum(r, q) - 0.25) / 0.55, 0, 1)
            weights = 1 + 3 * hard
            weights /= weights.mean()
        margins = []
        for seed in SEEDS:
            pred, report = fit_one(folder, variant, seed, matrix, keys, d, t, y, weights)
            fits[f'{variant}_{seed}'] = report
            margins.append(pred)
            gc.collect()
        scores[variant] = expit(np.mean(margins, axis=0))
        del matrix
    return scores


def fit(output):
    d, t, _, y = packet()
    model_dir = output / 'weights'
    model_dir.mkdir()
    scores = controls(d)
    fits = {}
    banks = {}

    def load(key, build, threads):
        with threadpool_limits(limits=threads, user_api='blas'):
            values, names, sha = feature_bank(key, build)
        banks[key] = {'sha256': sha, 'same_matrix': sha == MATERIALS['optional']['cache'][key]['fields_sha256']}
        return values, names

    witness, keys = load('witness/witness_r5.npz', f5_witness.construct, 1)
    views = train_group(model_dir, WITNESS, witness, keys, d, t, y, fits)
    scores.update({'ordinary__ligand_' + arm + '_k180': value for arm, value in views.items()})
    del witness
    gc.collect()
    project, k1 = load('fields/project.npz', f5_project.construct, 3)
    channel, k2 = load('fields/channel.npz', f5_channel.construct, 1)
    fields = np.column_stack((project, channel))
    del project, channel
    gc.collect()
    heads = train_group(model_dir, SUPPORT, fields, k1 + k2, d, t, y, fits)
    scores['ordinary__support_log_180'] = expit(
        np.mean([logit(heads[name].clip(1.0e-8, 1.0 - 1.0e-8)) for name in SUPPORT], axis=0)
    )
    require(
        set(scores) == set(MATERIALS['score_array_sha256']) and set(fits) == set(MATERIALS['original_fits']),
        'unexpected model set',
    )
    return scores, fits, banks
