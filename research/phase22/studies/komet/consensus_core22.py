"""Validation-only probability pooling with receptor- and molecule-resampled threshold stability."""

from pathlib import Path
import os
import sys

import numpy as np
import km_sources22 as c

sys.path.insert(0, str(Path(os.environ.get('F5_BASE_CODE', c.HERE.parent / 'f5')).resolve()))
import f5_data as D

T, V, N = c.TRAIN, c.VALID, c.ASSESS
HOME = Path(os.environ['F5_KM']).resolve()
ROOT = HOME / 'consensusA'
COSTS = (1629, 1842, 2338)
PIN = '7f7c1dd044bc55bf3a4b55a04f1b4a4f258fd3bb0bf267a1702e8bf2be91d816'
GROUPS = {'paired': ('paired',), 'dual': ('dual',), 'graph': ('paired', 'graph'), 'rank': ('paired', 'rank')}
METHODS = ('average', 'odds', 'dispersion', 'lower')
DIRECTIONS = ('B', 'A')
SEED = 912493
BLOCK = 16
REPEATS = 1024


def base():
    link = c.HERE / 'consensus_bindings.json'
    assert c.digest(link) == PIN
    fixed = c.read(link)
    inputs = {}
    prior = HOME / 'reciprocal/locked'
    root = HOME / 'degreeA'
    card = c.read(prior / 'lock.json')
    source = c.read(root / 'receipt.json')
    assert not card['reviewed'] and card['validation'] == V and card['application'] == N
    assert c.digest(prior / 'scores.npz') == card['out'] and c.digest(root / 'result.npz') == source['predictions']
    with np.load(prior / 'scores.npz', allow_pickle=False) as z:
        for key, digest in fixed['reciprocal'].items():
            v = z['scores'][:, card['names'].index(key)]
            assert c.vector(v) == digest == card['scores'][key]
            inputs[key] = v
    with np.load(root / 'result.npz', allow_pickle=False) as z:
        for key, digest in fixed['degree'].items():
            v = z[key]
            assert c.vector(v) == digest == source['vectors'][key]
            inputs[key] = v
    val = D.validation()
    assert c.vector(val) == fixed['validation'] and len(val) == V
    return inputs, val


def join(x, method):
    assert np.isfinite(x).all() and x.min() > 0 and x.max() < 1
    if method == 'average':
        return x.mean(0)
    if method == 'lower':
        return x.min(0)
    z = np.log(x) - np.log1p(-x)
    reduced = z.mean(0)
    if method == 'dispersion':
        reduced -= 0.5 * z.std(0)
    else:
        assert method == 'odds'
    return 1 / (1 + np.exp(-reduced))


def scores(base):
    out = {}
    for side in DIRECTIONS:
        prior = base[side + '_both_full']
        out[side + '_anchor'] = prior
        for series, other in GROUPS.items():
            members = np.stack([prior, *[base[k] for k in other]])
            for method in METHODS:
                out['_'.join([side, series, method])] = join(members, method)
    assert len(out) == 34
    return out


class Order:
    def __init__(self, x):
        self.order = np.argsort(-x, kind='stable')
        v = x[self.order]
        self.last = np.flatnonzero(np.r_[np.diff(v) != 0, True])
        self.cuts = v[self.last]

    def evaluate(self, w, y):
        ix = self.order
        values = w[:, ix]
        count = values.cumsum(1)[:, self.last]
        hits = (values * y[ix]).cumsum(1)[:, self.last]
        pos = hits[:, -1:]
        n = count[:, -1:]
        score = (hits * n - pos * count) / np.sqrt(np.maximum(count * (n - count) * pos * (n - pos), 1))
        score[np.diff(count, axis=1, prepend=0) == 0] = -np.inf
        assert pos.min() > 0 and (n > pos).all()
        best = score.argmax(1)
        row = np.arange(len(w))
        calls = count[row, best]
        tp = hits[row, best]
        return self.cuts[best], calls, tp, score[row, best], tp / calls, tp / pos[:, 0]


def draw(axis, rng):
    unique, index = np.unique(axis, return_inverse=True)
    size = len(unique)
    count = rng.integers(size, size=(BLOCK, size)) + size * np.arange(BLOCK)[:, None]
    return np.bincount(count.ravel(), minlength=size * BLOCK).reshape(BLOCK, size)[:, index.ravel()].astype(float)


def sample(orders, y, t, g):
    rng = np.random.default_rng(SEED)
    assert REPEATS % BLOCK == 0
    out = {name: [] for name in orders}
    for _ in range(0, REPEATS, BLOCK):
        w = draw(g, rng) * draw(t, rng)
        for name, operator in orders.items():
            out[name].append(operator.evaluate(w, y)[4])
    return {k: np.concatenate(v) for k, v in out.items()}


def budget(x, size):
    cutoff = np.partition(x, len(x) - size)[len(x) - size]
    above = x > cutoff
    equal = x == cutoff
    value = above + equal * ((size - above.sum()) / equal.sum())
    assert abs(value.sum() - size) < 1e-9
    return value


def select(candidates, y):
    _, t, g, _ = D.packet()
    orders = {k: Order(x[:V]) for k, x in candidates.items()}
    variability = sample(orders, y, t[T : T + V], g[T : T + V])
    table = []
    decision = {}
    for side in DIRECTIONS:
        subset = []
        for key, x in candidates.items():
            if not key.startswith(side + '_'):
                continue
            cut, n, h, mcc, prec, rec = (float(v[0]) for v in orders[key].evaluate(np.ones((1, V)), y))
            verify = x[:V] >= cut
            assert verify.sum() == n and verify @ y == h
            lo, med, hi = np.quantile(variability[key], [0.10, 0.50, 0.90])
            row = dict(
                method=key,
                assignment=side,
                validation=V,
                cutoff=cut,
                calls=int(n),
                reports=int(h),
                precision=prec,
                recall=rec,
                mcc=mcc,
                brier=float(np.square(x[:V] - y).mean()),
                precision_p10=float(lo),
                precision_p50=float(med),
                precision_p90=float(hi),
            )
            if not subset:
                assert key == side + '_anchor'
                anchor = row
            row['eligible'] = (
                row['mcc'] >= anchor['mcc'] and row['recall'] >= anchor['recall'] and row['brier'] <= anchor['brier']
            )
            subset.append(row)
        options = [r for r in subset if r['eligible']]
        assert options and len(subset) == 17
        for key in ('precision_p10', 'precision', 'mcc'):
            winner = max(options, key=lambda entry: (entry[key], entry['mcc'], -entry['brier']))
            decision[side + '_' + key] = winner['method']
        table.extend(subset)
    decision['A_transfer'] = 'A_' + decision['B_precision_p10'][2:]
    assert decision['A_transfer'] in candidates
    return table, decision


def prepare():
    data, y = base()
    candidates = scores(data)
    table, selected = select(candidates, y)
    extras = ('Komet', 'paired', 'dual', 'graph', 'rank', 'tail')
    measures = {**candidates, **{k: data[k] for k in extras}}
    levels = {r['method']: r['cutoff'] for r in table}
    for k in extras:
        levels[k] = float(Order(data[k][:V]).evaluate(np.ones((1, V)), y)[0][0])
    matrix = np.column_stack(list(measures.values()))
    cut = np.array(list(levels.values()))
    decisions = (matrix >= cut[None, :]).T
    bids = np.stack([[budget(x[V:], amount) for amount in COSTS] for x in measures.values()])
    names = list(measures)
    packed = dict(scores=matrix, cut=cut, flags=decisions, weights=bids)
    book = dict(
        names=names,
        methods={k: c.vector(v) for k, v in measures.items()},
        decisions={k: c.vector(v) for k, v in packed.items()},
        validation=table,
        selected=selected,
        draws=REPEATS,
        seed=SEED,
        training=T,
        validation_n=V,
        held=N,
        bindings=PIN,
        design=c.digest(c.HERE / 'CONSENSUS.md'),
        program=c.digest(Path(__file__)),
        labels=c.vector(y),
        budgets=list(COSTS),
        unseen=True,
        reviewed=False,
    )
    return book, packed


def lock():
    assert __debug__ and 'F5_REVIEW' not in os.environ and not ROOT.exists() and not ROOT.is_relative_to(c.HERE)
    card, arr = prepare()
    ROOT.mkdir()
    c.save(ROOT / 'scores.npz', arr)
    c.save(ROOT / 'lock.json', {**card, 'archive': c.digest(ROOT / 'scores.npz')})
    print('Validation selections', card['selected'])
    for r in card['validation']:
        if r['method'] in card['selected'].values():
            print(r)
    print('Sealed', len(card['names']), c.digest(ROOT / 'lock.json'))


def check(pin):
    assert __debug__ and pin == c.digest(ROOT / 'lock.json')
    card = c.read(ROOT / 'lock.json')
    spec, arr = prepare()
    assert {**spec, 'archive': c.digest(ROOT / 'scores.npz')} == card
    with np.load(ROOT / 'scores.npz', allow_pickle=False) as z:
        for k, v in arr.items():
            np.testing.assert_array_equal(v, z[k])
    return card, arr


if __name__ == '__main__':
    lock()
