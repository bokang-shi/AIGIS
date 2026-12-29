"""Ten-slot experimental Independent Prediction. Only NumPy, no archive or model imports.

Call rank on eligible parent rows only. The returned rows are ready for a
separate, optional series_rare_api18.predict(... )['local_deadline'].
All arrays are aligned by parent, on the same 20,429-row human catalogue.
A charge of -.5 multiplies unfamiliar credit by 1/sqrt(2) relative to 0.
"""
import numpy as np

N = 20429
HISTORY = ('shared', 'shared_static', 'time_conditional', 'standard', 'original', 'solo')
BOARD = ('strict_all_base', 'strict_all_prior', 'strict_all_prior_sure')


def _require(ok, text):
    if not ok:
        raise ValueError('Historical union ' + text)


def _take(v, j):
    return np.take_along_axis(v, j, axis=1)


def _w(rank):
    return np.where(rank > 0, 1.7 / (rank + .7), 0.)


def _expit(x):
    return np.exp(-np.logaddexp(0., -x))


def _positions(ids, pool, common=None):
    equal = ids[:, :, None] == pool[:, None, :]
    if common is not None:
        seen = (pool >= 0) & common[pool.clip(min=0)]
        return (equal * (seen * seen.cumsum(1))[:, None, :]).sum(2)
    return np.where(equal.any(2), equal.argmax(2) + 1, 0)


def _distinct(ids):
    j = np.argsort(ids, axis=1, kind='stable')
    y = _take(ids, j)
    good = (y >= 0) & np.column_stack((np.ones(len(ids), bool), y[:, 1:] != y[:, :-1]))
    keep = np.zeros_like(good)
    np.put_along_axis(keep, j, good, axis=1)
    return keep


def _union(ids, mask, projected, direct, strict, temporal, full):
    # Compare only historically available identities. Missing capacity stays
    # in its original chemical position. A missing nomination adds no vote.
    a, b, h = (_positions(ids, v, projected) for v in (direct, strict, temporal))
    grade = .49 * _w(a) + .10 * _w(b) + .41 * _w(h)
    valid = mask & full & (grade > 0.)
    rank = np.where(valid, np.where(a == 1, 3., grade), -1.)
    pick = np.argsort(-rank, axis=1, kind='stable')
    occupied = full[:, :10]
    address = np.where(occupied, _take(pick, occupied.cumsum(1)-1), np.arange(10)[None, :])
    _require((_take(rank, address)[occupied] > 0.).all(), 'insufficient historical body')
    return _take(ids, address)


def _curve(r, response, projected, mask):
    # The unprotected score estimates direct marginal pressure. The actual
    # direct identities come from _union and keep the unmatched positions.
    first, strict, past, other = r
    conditional = np.where(past > 0, .73 + .37 * _expit(_take(response, (past-1).clip(min=0))), 1.)
    scores = .49 * _w(first) + .09 * _w(other) + .15 * _w(strict) + .27 * _w(past) * conditional
    scores /= np.where(projected, 1., np.sqrt(.73))
    scores[:, 0] = np.maximum(scores[:, 0], scores.max(1) + .001)
    j = np.argsort(-np.where(mask & (scores > 0.), scores, -1.), axis=1, kind='stable')[:, :10]
    strength = _take(scores, j)
    t = np.arange(1., 11.)[None, :]
    mass = t ** -1.65 * (.5 + .5 * strength / strength[:, :1] * t ** .72)
    mass *= .97 + .03 * (_take(past, j) > 0)
    mass = np.minimum.accumulate(mass, axis=1)
    return np.log(mass / mass[:, :1])


def _check(known, available, x, rarity):
    _require(known.shape == available.shape == rarity.shape == (N,), 'axis mismatch')
    _require(known.dtype == available.dtype == bool and known.sum() == 1593 and available.sum() == 1353
             and not (available & ~known).any(), 'incorrect support')
    _require(np.all((0. <= rarity) & (rarity <= 1.)), 'invalid prior')
    n = len(x['refine'])
    _require(0 < n <= 1024, 'batch size')
    for key in ('refine', 'strict', 'specific', 'queue', *HISTORY, *BOARD):
        v = x[key]
        _require(v.ndim == 2 and v.shape == (n, 12 if key in HISTORY else 10), 'shape ' + key)
        _require(v.dtype.kind in 'iu' and v.min() >= 0 and v.max() < N and _distinct(v).all(), 'order ' + key)
        if key not in BOARD:
            _require(np.all(known[v] == (key in ('refine', 'strict', 'specific'))), 'role ' + key)
    t = x['supplement']
    _require(t.dtype.kind == 'i' and t.shape == (n, 10) and t.min() >= -1 and t.max() < N, 'projection')
    _require(np.array_equal(_distinct(t), t >= 0) and available[t[t >= 0]].all(), 'historical identity')
    _require((known[x[BOARD[2]]].all(1) | (x[BOARD[1]] == x[BOARD[2]]).all(1)).all(), 'protected role')
    for key in ('priority', 'response', 'confidence', 'specific_confidence'):
        v = x[key]
        _require(v.shape == ((n,) if 'confidence' in key else (n, 10)) and np.isfinite(v).all(), 'score ' + key)
    _require((np.diff(x['priority'], axis=1) <= 0).all(), 'temporal order')
    _require(x['safe'].shape == (n,) and x['matches'].shape == (n, 3)
             and x['safe'].dtype == x['matches'].dtype == bool and x['safe'].all()
             and not x['matches'].any(), 'requires alias-screened parents')


def rank(known, available, forecasts, rarity, *, cost=-.5):
    """Return n by 10 expanded-axis integer identities. No cross-parent access."""
    x = forecasts
    _check(known, available, x, rarity)
    _require(np.isscalar(cost) and np.isfinite(cost), 'invalid price')
    direct, strict, temporal, specific = (x[k] for k in ('refine', 'strict', 'supplement', 'specific'))
    ids = np.column_stack((direct, strict, temporal)).astype('i4')
    unique = _distinct(ids)
    covered = available[ids.clip(min=0)] & (ids >= 0)
    supported = _union(ids, unique, available, direct, strict, temporal, covered)
    r = [_positions(ids, pool) for pool in (direct, strict, temporal, specific)]
    p, y = (x[k].astype('f8') for k in ('priority', 'response'))
    d = _curve(r, y, covered, unique)
    queue = x['queue']
    def vote(key):
        return _w(_positions(queue, x[key]))
    movement = np.clip(vote('shared') - vote('shared_static'), -.6, .95)
    recent = .48 * vote('time_conditional') + .24 * vote('standard') + .28 * movement
    text = .55 * vote('solo') + .45 * vote('original')
    depth = np.arange(1., 11.)[None, :]
    proposal = np.minimum.accumulate(depth**-1.48 * (.89 + .16 * recent + .06 * text), axis=1)
    u = np.log(proposal / proposal[:, :1])
    # Risk of displacing direct evidence when the historical methods disagree.
    source, side = (x[k].astype('f8') for k in ('confidence', 'specific_confidence'))
    exposed = np.clip(.68 * source + .32 * side - .48, -2.5, 3.4)
    fp, hist, spec = (r[k][:, 0] for k in (1, 2, 3))
    t = np.where(covered[:, 0], _w(hist), .5)
    agreement = 1.6 * (t-.5) + .42 * (_w(fp)-.5) + .25 * (_w(spec)-.5)
    leader, response = p[:, 0], y[:, 0]
    h = (np.clip(leader + np.log(20.), -3.5, 3.5)
         + .55 * np.clip(response - np.log(2.), -2.5, 2.5)
         + .42 * np.clip(np.log(1. + (leader-p[:, 1])) - np.log(2.), -1.2, 1.8))
    cover = np.where(covered[:, 0], h, exposed)
    disagreement = .35 * abs(cover-exposed) + .4 * abs(source-side)
    spread = np.sqrt(1. + .42 * disagreement**2)
    evidence = (.76 * (1.6 * exposed) + .24 * (1.42 * cover + .7 * agreement)) / spread**.5
    base, prior, protected = (x[k] for k in BOARD)
    evidence += .37 * known[protected].all(1)
    matched = (base[:, 0] == prior[:, 0]) & ~known[base[:, 0]]
    agreed = matched[:, None] & (queue == base[:, :1])
    overlap = (_w(_positions(queue, base)) * _w(_positions(queue, prior)))**.5
    trust = ((hist == 1) & covered[:, 0]) * _expit(x['response'][:, 0] - .69) * _expit(x['priority'][:, 0] + 2.)
    reward = 1.35 * overlap + .55 * agreed + 1.1 * agreed + overlap * rarity[queue] - .62 * agreed * trust[:, None]
    # Separate first-choice corroboration and expected breadth of active alternatives.
    positive = _expit(2. * (response-.69)) * _expit(2. * (leader+3.))
    close = .5 * (fp == 1) + .5 * (spec == 1)
    consensus = (.5 * t + .5 * close) * _expit(1.45 * (response-.69)) * _expit(1.45 * (leader+3.))
    rescue = _expit(2. * (x['specific_confidence']-.48))
    joint = 2.7 * (hist == 1) * positive + .88 * np.clip(.74 * consensus + .26 * rescue, 0., 1.)
    direction = 3.45 * consensus + .38 * rescue
    d[:, 0] += np.maximum(joint, .58 * direction)
    mass = np.exp(p - p[:, :1]) * _expit(y-.69) * (temporal >= 0)
    visible = _expit(leader + np.log(20.)) * (temporal[:, 0] >= 0)
    alternatives = np.log1p(mass[:, 1:].sum(1)) * visible
    u[:, 1:] -= (.91 + 1.3 * np.clip(alternatives-.12, -.2, .95))[:, None]
    bids = np.column_stack((d + evidence[:, None] - np.log(2.) * cost, np.minimum.accumulate(u+reward, axis=1)))
    idx = np.argsort(-bids, axis=1, kind='stable')[:, :10]
    out = _take(np.column_stack((supported, queue)), idx)
    _require(_distinct(out).all(), 'duplicate recipient')
    return out

