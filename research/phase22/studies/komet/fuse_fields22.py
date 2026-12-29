"""Protein-conditional controls with no access to validation or assessment outcomes."""

import numpy as np
import controls_km22 as a
import locks_routekm22 as route

c, D = a.c, a.D
T, V, N = c.TRAIN, c.VALID, c.ASSESS
ROOT = a.ROOT / 'experts'
BRANCHES = ('replica', 'self', 'dual', 'support', 'rotated')
OPINIONS = ('rank_aigis', 'rank_komet', 'pool', 'boundary', 'prefer', 'reverse')
ASSISTED = set(BRANCHES[2:]) | set(OPINIONS[2:])


def supports(matrix, labels, training):
    # One trial receiver always omits all members of its own outer group.
    n = len(matrix)
    assert matrix.shape == (n, n) and labels.shape == (n,) and np.isfinite(matrix).all()
    available = np.unique(training)
    result = np.full((n, 2), np.nan)
    for i in range(5):
        query = np.flatnonzero(labels == i)
        source = available[labels[available] != i]
        assert len(source) >= 8 and len(query) > 0 and not np.intersect1d(source, query).size
        scores = matrix[np.ix_(query, source)].astype('d')
        top = np.partition(scores, -8, axis=1)[:, -8:]
        result[query, 0] = top.max(1)
        result[query, 1] = np.sqrt(np.mean(top**2, 1))
    assert np.isfinite(result).all() and np.all(result[:, 1] <= result[:, 0] + 1e-12)
    return result


def sources(pack, komet):
    own = a.h.cfg.prior.kernel()
    external = komet['proteins'].astype('d')
    external /= np.sqrt(np.outer(np.diag(external), np.diag(external)))
    assert np.isfinite(external).all() and external.min() > 0 and external.max() < 1.000001
    receptor = pack['t']
    values = {}
    for side in ('A', 'B'):
        v1 = supports(own, pack[side], receptor[:T])
        v2 = supports(external, pack[side], receptor[:T])
        np.testing.assert_array_equal(v1[receptor, 0], pack[side + '_signals'][:, 3, :].max(1))
        values[side] = (v1, v2)
    preferred, maximum, summary = route.affinities(pack)
    np.testing.assert_array_equal(values['A'][0][:, 1] - values['B'][0][:, 1], summary)
    return values


def signed(raw):
    assert raw.shape[:2] == (6, 3)
    mean = raw.mean((0, 1))
    rms = np.sqrt(np.mean(raw * raw, (0, 1)))
    result = mean / np.maximum(rms, 1e-10)
    assert np.isfinite(result).all() and abs(result).max() < 1.000001
    return result


def contrast(full, inner):
    x = full[:, None]
    return (x - inner) / (np.abs(x) + np.abs(inner) + 1e-5)


def deletion(x, y):
    assert x.shape == y.shape and x.shape[1] == 5
    cross = x * y
    a = x - x.mean(1, keepdims=True)
    b = y - y.mean(1, keepdims=True)
    xy = x - y
    take = lambda v, idx: v[np.arange(len(v)), idx]
    return dict(
        together=cross.mean(1),
        most=cross.max(1),
        least=cross.min(1),
        sign=(cross > 0).mean(1),
        spread=(xy**2).mean(1),
        centered=(a * b).mean(1),
        difference_at_xmax=take(xy, x.argmax(1)),
        difference_at_xmin=take(xy, x.argmin(1)),
        difference_at_ymax=take(xy, y.argmax(1)),
        difference_at_ymin=take(xy, y.argmin(1)),
    )


def interaction(raw, ext, first, second, kind):
    specific, ranking = raw
    left, right = signed(specific), signed(ranking)
    ca = np.minimum(left, right)
    if kind == 'self':
        ca = left
        cb = right
        second = first
        x = specific.mean(1)
        y = ranking.mean(1)
    else:
        assert kind in ('support', 'rotated')
        cb = signed(ext)
        x = raw.mean(2).min(0)
        y = ext.mean(1)
    # Support is RMS affinity to the best eight retained training receptors.
    aa, bb = first[:, 1], second[:, 1]
    features = dict(
        maximum_a=first[:, 0],
        rms_a=aa,
        maximum_b=second[:, 0],
        rms_b=bb,
        specific=left,
        ranking=right,
        second=cb,
        disagreement=ca - cb,
        loss_disagreement=abs(left - right),
        mismatch=abs(ca - cb),
        both=ca * cb,
        minimum=np.minimum(ca, cb),
        trust_first=ca * aa,
        trust_second=cb * bb,
        trust_gap=(aa - bb) * (ca - cb),
        trust_both=aa * bb,
        adjusted_minimum=np.minimum(ca * aa, cb * bb),
        adjusted_gap=abs(ca * aa - cb * bb),
    )
    dx = contrast(x[5], x[:5].T)
    dy = contrast(y[5], y[:5].T)
    if kind == 'rotated':
        dy = np.roll(dy, 1, axis=1)
    # Only the last ten fields may differ between support and rotated.
    return {**features, **deletion(dx, dy)}


def design(pack, side, arm, ext, affinity):
    assert arm in BRANCHES
    raw = pack[side + '_margins']
    t = pack['t']
    assert raw.shape == (2, 6, 3, c.SIZE)
    fields = a.f.summary(raw, pack[side + '_signals'])[0]
    xf = np.column_stack(list(fields.values())).astype('f')
    offset = (raw.mean((1, 2)) - raw.std((1, 2))).min(0)
    np.testing.assert_array_equal(offset, fields['margin'])
    names = ['a_' + key for key in fields]
    if arm in ('replica', 'self'):
        partner = xf
    else:
        partner, _, schema = a.features(ext)
        assert schema == list(fields)
    columns = [xf, partner]
    names += ['b_' + key for key in fields]
    if arm in ('support', 'rotated', 'self'):
        base = affinity[0][t]
        other = affinity[1][t] if arm != 'self' else base
        terms = interaction(raw, ext, base, other, arm)
        columns.append(np.column_stack(list(terms.values())).astype('f'))
        names += list(terms)
    z = np.column_stack(columns).astype('f')
    assert z.shape == (c.SIZE, len(names)) and len(set(names)) == len(names)
    assert np.isfinite(z).all()
    if arm in ('replica', 'self'):
        np.testing.assert_array_equal(z[:, :29], z[:, 29:58])
    return z, offset, names


def mid(q, sample):
    s = np.sort(sample)
    assert len(s) > 0 and np.isfinite(s).all() and np.isfinite(q).all()
    return (np.searchsorted(s, q, side='left') + np.searchsorted(s, q, side='right')) / (2 * len(s))


def opinions(first, second, receptors, support, rows, q):
    assert rows.max() < T <= q.min() and not np.intersect1d(receptors[q], receptors[rows]).size
    u, v = mid(first[q], first[rows]), mid(second[q], second[rows])
    observed = np.unique(receptors[rows])
    left, right = [mid(a[receptors[q], 1], a[observed, 1]) for a in support]
    weight = 0.5 + 0.3 * (left - right)
    assert weight.min() >= 0.19999 and weight.max() <= 0.80001
    out = np.stack([u, v, (u + v) / 2, np.minimum(u, v), weight * u + (1 - weight) * v, (1 - weight) * u + weight * v])
    assert np.isfinite(out).all() and out.min() >= 0 and out.max() <= 1
    np.testing.assert_allclose(out[4] + out[5], 2 * out[2], rtol=1e-15, atol=1e-15)
    return out


def pooling(pack, side, external, affinity, groups, folds):
    raw = pack[side + '_margins']
    first = (raw.mean((1, 2)) - raw.std((1, 2))).min(0)
    second = external.mean((0, 1))
    out = np.full((len(OPINIONS), 3, 3, V + N), np.nan)
    for iteration, r in enumerate(a.KNOBS):
        for i in range(5):
            for j in range(8):
                token = f'{side}_{r}_{i}_{j}'
                q, draws, info = a.fit.selection(groups[r], pack[side], pack['t'], r, i, j)
                assert folds[token]['choice'] == info
                for seed, rows in enumerate(draws):
                    assert np.isnan(out[:, iteration, seed][:, q - T]).all()
                    out[:, iteration, seed][:, q - T] = opinions(first, second, pack['t'], affinity, rows, q)
    assert np.isfinite(out).all()
    return {k: v for k, v in zip(OPINIONS, out.mean((1, 2)), strict=True)}
