"""Learn a matched ordinal, exposure or conditional response calibration under nested double omission."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os, multiprocessing as mp, time
import numpy as np
from scipy.sparse import coo_matrix
from scipy.linalg import solve
from scipy.special import expit
import lightgbm as lgb
import votes22 as q
import bridge_train22 as bridge

a, b, v, s, h = q.a, q.b, q.v, q.s, q.h
ARMS = ('protein', 'exposure', 'history', 'ordinal', 'response', 'shuffle0', 'shuffle1')
HEADS = ('linear', 'boost')
FORECASTS = tuple(x + '_' + k for x in HEADS for k in ARMS)
SEED = bridge.STARTS[0]
STEPS = bridge.STEPS
BLOCK = 96


def pair_mass(kernel, donor, partner, weights, transfer, query, opposite):
    panel = coo_matrix((weights, (donor, partner)), shape=(transfer.shape[1], kernel.shape[1])).tocsr()
    raw = panel @ kernel.T
    out = []
    # Join only the requested coordinates. No candidate population enters a feature.
    for j in range(0, len(query), BLOCK):
        part = slice(j, j + BLOCK)
        out.append(np.einsum('ij,ij->i', transfer[query[part]], raw.T[opposite[part]], optimize=False))
    return np.concatenate(out)


def panels(y, bank, partner, tar, opp, source, proposed, sd, key, axis, base):
    name = q.ROUTES[axis]
    matrix = []
    deg = np.bincount(bank).astype('d')
    pos = np.bincount(bank, weights=y)
    _, weight, perm = q.donor(bank, y, (sd, key, axis))
    for geom, raw, cand in zip(q.POLICY, source, proposed, strict=True):
        dense = raw.astype('d')
        kernel = cand.astype('d') ** 4
        prior, A, _ = q.normalize(weight[:, 1], dense)
        mu, B, cold = q.normalize(weight[:, 0], dense)
        norm = (A**2).sum(1)
        scale = np.column_stack(
            (
                dense.mean(1),
                dense.max(1),
                dense.std(1),
                np.log1p((dense**4).sum(1)),
                A.max(1),
                norm,
                A @ np.log1p(deg),
                A @ (deg == 1),
            )
        )
        mixed = np.column_stack(
            (
                B.max(1),
                (B**2).sum(1),
                A @ weight[:, 0],
                A @ (weight[:, 0] > 0),
                A @ ((pos + 1) / (deg + 2)),
                B @ ((pos + 1) / (deg + 2)),
                cold,
            )
        )

        def channel(k):
            return base[:, q.FORECASTS.index(name + '_' + geom + '_' + k)]

        near, broad = channel('near_support'), channel('broad_support')
        take = np.column_stack((near, broad))
        all_mass = pair_mass(kernel, bank, partner, 1.0 / deg[bank], A, tar, opp)
        exposed = np.column_stack((take, near - broad, scale[tar], np.log(all_mass + 1.0e-7)))
        hidden = pair_mass(kernel, bank, partner, 1.0 / deg[bank], B, tar, opp)
        history = np.column_stack((mixed[tar], np.log(hidden + 1.0e-7)))
        ordinal = {}
        response = {}
        for i, signs in enumerate((y, *perm[:2])):
            stem = 'rank' if i == 0 else f'shuffle{i - 1}'
            mass = channel('near_' + stem)
            wide = channel('broad_' + stem)
            diff = mass - wide
            ordinal[i] = np.column_stack((mass, wide, diff, diff * mixed[tar, 1]))
            u = pair_mass(kernel, bank, partner, signs / np.maximum(pos[bank], 1.0), B, tar, opp)
            w = pair_mass(kernel, bank, partner, (1 - signs) / np.maximum((deg - pos)[bank], 1.0), B, tar, opp)
            assert np.all(u >= 0) and np.all(w >= 0)
            ratio = np.log(u + 1.0e-7) - np.log(w + 1.0e-7)
            response[i] = np.column_stack((ordinal[i], u, w, u - w, ratio))
        matrix.append((take, exposed, history, ordinal[0], response[0], response[1], response[2]))
    return matrix


def derive(chem, bio, d, p, qd, qp, y, sd, key):
    values, _, _ = q.fit(chem, bio, d, p, qd, qp, y, sd, key)
    left = panels(y, p, d, qp, qd, bio, chem, sd, key, 0, values)
    right = panels(y, d, p, qd, qp, chem, bio, sd, key, 1, values)
    rows = left + right
    fused = {}
    for i, arm in enumerate(ARMS):
        groups = left if i == 0 else rows
        indices = [0] if i == 0 else [1] if i == 1 else [1, 2] if i == 2 else [1, 2, i]
        x = np.column_stack([r[k] for k in indices for r in groups])
        assert np.isfinite(x).all() and len(x) == len(qd)
        fused[arm] = x
    for name in ('ordinal', 'response', 'shuffle0', 'shuffle1'):
        np.testing.assert_array_equal(fused[name][:, : fused['history'].shape[1]], fused['history'])
    assert fused['response'].shape == fused['shuffle0'].shape == fused['shuffle1'].shape
    return fused, values


def geometry(data, bank, apply, sd, key):
    b.disjoint(data, bank, apply)
    (dx, d), (dq, qd), (tx, p), (tq, qp) = v.partition(data, bank, apply)
    x = v.similarity(VIEWS, 'chemical', dq, dx)
    r = v.similarity(VIEWS, 'protein', tq, tx)
    y = data['y'][bank].astype('i4')
    args = [u.ravel() for u in (d, p, qd, qp)]
    features, base = derive(x, r, *args, y, sd, key)
    record = dict(
        key=key,
        fit=len(bank),
        apply=len(apply),
        source=b.digest(bank),
        receiving=b.digest(apply),
        labels=b.digest(y),
        channels={k: b.digest(w) for k, w in features.items()},
        ordinal=b.digest(base),
    )
    return features, record


def nested(data, i, j, sd, cell):
    fold = data['fold']
    assert len(np.unique(fold[i])) == 9
    fields = {}
    notes = []
    seen = np.zeros(len(i), 'i4')
    for stage in np.unique(fold[i]):
        train, query = b.cut(fold[i], int(stage))
        a0, a1 = i[train], i[query]
        assert len(np.unique(fold[a0])) == 4
        b.disjoint(data, a0, j)
        b.disjoint(data, a1, j)
        feat, cert = geometry(data, a0, a1, sd, 16 * (cell + 1) + int(stage))
        for arm, value in feat.items():
            if arm not in fields:
                fields[arm] = np.full((len(i), value.shape[1]), np.nan)
            fields[arm][query] = value
        seen[query] += 1
        notes.append(cert)
    assert np.all(seen == 1) and all(np.isfinite(x).all() for x in fields.values())
    target, evidence = geometry(data, i, j, sd, cell)
    return fields, target, notes + [evidence]


def cells(data, i):
    ids = []
    for field in ('drug', 't'):
        joint = np.column_stack((data[field][i], data['fold'][i]))
        group = np.unique(joint, axis=0, return_inverse=True)[1].ravel()
        ids.append(group)
    return ids


def design(x, mean, sd):
    return np.column_stack((np.ones(len(x)), np.clip((x - mean) / sd, -6.0, 6.0) / np.sqrt(x.shape[1])))


def restore(X, model, arm):
    tree = lgb.Booster(model_str=model['boost_' + arm].tobytes().decode())
    score = tree.predict(X, num_threads=1, raw_score=True)
    z = design(X, model['mean_' + arm], model['scale_' + arm])
    linear = z @ model['linear_' + arm]
    return linear, expit(score)


def train(fields, target, data, i):
    d, p = cells(data, i)
    y = data['y'][i].astype('i4')
    objective = bridge.loss.Loss(y, d, p)
    plan = h.setup(d, p, y)
    estimates = {}
    params = {}
    widths = {}
    for arm in ARMS:
        X = fields[arm]
        Z = target[arm]
        settings = dict(bridge.SETTINGS, seed=SEED)
        settings.update(
            objective=objective.objective('balanced'), bagging_fraction=1.0, bagging_freq=0, feature_fraction=1.0
        )
        fitted = lgb.train(settings, lgb.Dataset(X, label=y), num_boost_round=STEPS)
        assert 0 < fitted.current_iteration() <= STEPS
        output = fitted.predict(Z, num_threads=1, raw_score=True)
        params['boost_' + arm] = np.frombuffer(fitted.model_to_string().encode(), dtype='u1')
        mean = X.mean(0)
        sd = np.maximum(X.std(0), 1.0e-6)
        linear = design(X, mean, sd)
        G, rhs = h.normal(linear, y, plan)
        beta = solve(G, rhs, assume_a='pos')
        np.testing.assert_allclose(G @ beta, rhs, atol=1.0e-7)
        params.update({'mean_' + arm: mean, 'scale_' + arm: sd, 'linear_' + arm: beta})
        loc, prob = restore(Z, params, arm)
        np.testing.assert_array_equal(prob, expit(output))
        estimates.update({'linear_' + arm: loc, 'boost_' + arm: prob})
        widths[arm] = X.shape[1]
    result = np.column_stack([estimates[x] for x in FORECASTS])
    assert np.isfinite(result).all()
    return result, params, widths, objective.counts


def worker(task):
    sd, cell = task
    start = time.monotonic()
    z = DATA[sd]
    i, j = b.cut(z['fold'], cell)
    b.disjoint(z, i, j)
    stem = f'{sd}_{cell:02d}'
    past = MODEL / 'fits' / (stem + '.json')
    score = TMP / (stem + '.npz')
    assert b.sha(past) == PRIOR['files'][stem]
    first = b.get(past)
    assert first['issued'] == b.sha(score) and not first['held_outcomes']
    y = z['y'][i].astype('i4')
    ref = first['spec']
    assert ref['train'] == b.digest(i) and ref['held'] == b.digest(j)
    assert ref['training_labels'] == b.digest(y) and ref['design'] == PRIOR['design']
    spec = dict(
        sd=sd,
        cell=cell,
        train=b.digest(i),
        held=b.digest(j),
        prior=b.sha(past),
        training_labels=b.digest(y),
        design=SIGN,
    )
    receipt = OUT / 'fits' / (stem + '.json')
    model = receipt.with_suffix('.npz')
    issued = SCRATCH / (stem + '.npz')
    if receipt.exists() and issued.exists() and model.exists():
        check = b.get(receipt)
        assert check['spec'] == spec and b.sha(issued) == check['issued'] and b.sha(model) == check['model']
        return b.sha(receipt)
    fields, target, proof = nested(z, i, j, sd, cell)
    assert proof[-1]['ordinal'] == first['score']
    assert proof[-1]['labels'] == ref['training_labels']
    result, state, widths, groups = train(fields, target, z, i)
    sig = {k: b.digest(v) for k, v in state.items()}
    if not model.exists():
        b.save(model, **state)
    assert sig == {k: b.digest(w) for k, w in b.array(model).items()}
    b.save(issued, query=j, score=result)
    record = dict(
        spec=spec,
        state=sig,
        score=b.digest(result),
        issued=b.sha(issued),
        model=b.sha(model),
        size=model.stat().st_size,
        held_outcomes=False,
        panels=proof,
        fields={k: b.digest(x) for k, x in fields.items()},
        widths=widths,
        groups=groups,
    )
    if not receipt.exists():
        b.write(receipt, record)
    assert b.get(receipt) == record
    b.log('Nested', sd, cell, len(i), len(j), model.stat().st_size, round(time.monotonic() - start, 3))
    return b.sha(receipt)


def run(tag, series, fit_pin, workers):
    global OUT, SCRATCH, MODEL, TMP, PRIOR, VIEWS, DATA, SIGN
    assert __debug__ and 'F5_REVIEW' not in os.environ and series.isalnum() and 1 <= workers <= b.THREADS
    MODEL, TMP = s.paths(tag, 'votesA')
    assert b.sha(MODEL / 'issued.json') == fit_pin
    PRIOR = b.get(MODEL / 'issued.json')
    assert not PRIOR['reviewed'] and PRIOR['cohort'] == tag and len(PRIOR['files']) == 96
    assert PRIOR['design'] == b.sha(MODEL / 'design.json')
    spec = b.get(MODEL / 'design.json')
    assert spec['code'] == b.sha(Path(q.__file__)) and spec['forecasts'] == list(q.FORECASTS)
    OUT, SCRATCH = s.paths(tag, series)
    (OUT / 'fits').mkdir(parents=True, exist_ok=True)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    VIEWS, sig = b.views(tag, a.DRUG + q.m.VARS + ('linked',))
    assert sig == a.AXES[tag]
    DATA = {sd: b.pack(tag, sd) for sd in b.SEEDS}
    doc = OUT / 'design.json'
    rec = dict(
        tag=tag,
        policy='development',
        code=b.sha(Path(__file__)),
        plan=b.sha(Path(__file__).with_name('NEST.md')),
        fit=fit_pin,
        forecasts=list(FORECASTS),
        training=dict(steps=STEPS, seed=SEED, ridge=h.REG, lightgbm=lgb.__version__, arms=list(ARMS)),
        axes=sig,
    )
    if not doc.exists():
        b.write(doc, rec)
    assert b.get(doc) == rec
    SIGN = b.sha(doc)
    tasks = [(sd, tile) for sd in b.SEEDS for tile in range(16)]
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('fork')) as pool:
        done = list(pool.map(worker, tasks, chunksize=1))
    ledger = OUT / 'issued.json'
    summary = dict(
        cohort=tag,
        design=SIGN,
        files={f'{sd}_{cell:02d}': h for (sd, cell), h in zip(tasks, done, strict=True)},
        reviewed=False,
    )
    if not ledger.exists():
        b.write(ledger, summary)
    assert b.get(ledger) == summary
    b.log('Closed', tag, b.sha(ledger))
