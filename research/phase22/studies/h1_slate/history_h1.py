"""Weight training reports either by distinct panel or by distinct source. No test data readers."""

from types import SimpleNamespace
import numpy as np
from scipy.special import logit
import paths_h1 as p


L = p.PROTEINS + 1
A = p.PRIOR


def records(drop=None):
    path = p.s.D / 'training.npz'
    info = p.checked(path.with_suffix('.json'), p.HISTORY)
    assert info['file'] == p.s.PINS[path] and info['verified_connectivity']
    with np.load(p.pin(path, p.s.PINS[path])) as z:
        data, amount = z['records'], z['nm']
    if drop is not None:
        assert drop.dtype == bool and drop.shape == (len(data),)
        assert not np.isin(data[~drop, 0], data[drop, 0]).any()
        data, amount = data[~drop], amount[~drop]
    mol, target, endpoint, kind, relation, doc, assay, row = data.T
    assert (
        len(data) == 639648 - (0 if drop is None else int(drop.sum()))
        and np.all(np.isfinite(amount))
        and (amount > 0).all()
    )
    assert target.max() < p.PROTEINS and target.min() >= 0
    active = (amount <= 1000) & np.isin(relation, (0, 1, 2))
    weak = (amount >= 10000) & np.isin(relation, (0, 3, 4))
    code = mol.astype('i8') * p.PROTEINS + target
    between = np.intersect1d(code[active], code[weak])
    good = (active | weak) & ~np.isin(code, between)
    ix = np.flatnonzero(good)
    if drop is None:
        assert len(ix) == 477312 and len(between) == 4648
    rows = np.column_stack((mol, doc, kind, endpoint, target))[good]
    _, first = np.unique(rows, axis=0, return_index=True)
    keep = ix[first]
    g = rows[first, :-1]
    change = (g[1:] != g[:-1]).any(1)
    group = np.r_[0, change].astype('i8').cumsum()
    if drop is None:
        assert group[-1] == 302788 and len(keep) == 439678 and weak[keep].sum() == 79929
    return doc[keep], target[keep].astype('i8'), weak[keep], group


def directed(d, t, w, g, check):
    size = np.bincount(g)
    row = np.flatnonzero(~w)
    n = size[g[row]]
    owner = np.repeat(row, n)
    end = np.cumsum(size)
    offsets = np.repeat(end[g[row]] - n.cumsum(), n)
    other = np.arange(len(owner)) + offsets
    assert (g[owner] == g[other]).all()
    ok = owner != other
    a, b = owner[ok], other[ok]
    assert (d[a] == d[b]).all() and (t[a] != t[b]).all()
    if check:
        assert len(a) == 387536 + 64829 and w[b].sum() == 64829
    return d[a], t[a] * L + t[b], w[b]


def aggregate(source, labels, weak, document):
    if document:
        bins, loc, count = np.unique(source.astype('i8') * (L * L) + labels, return_inverse=True, return_counts=True)
        fraction = np.bincount(loc.ravel(), weights=weak) / count
        labels = bins % (L * L)
    else:
        fraction = weak
    axis, inv, n = np.unique(labels, return_inverse=True, return_counts=True)
    weak_mass = np.bincount(inv.ravel(), weights=fraction)
    return axis, n, weak_mass


def banks(drop=None):
    d, t, w, g = records(drop)
    pairs = directed(d, t, w, g, drop is None)
    out = {}
    for key, mode in [('report', False), ('paper', True)]:
        idx, count, neg = aggregate(d, t, w, mode)
        total = np.zeros(L, dtype='i8')
        total[idx] = count
        centre = (neg.sum() + 0.5) / (count.sum() + 1.0)
        marginal = np.full(L, centre)
        marginal[idx] = (neg + A * centre) / (count + A)
        axis, panel, fail = aggregate(*pairs, mode)
        # Append a sentinel for right-edge lookups.
        out[key] = SimpleNamespace(
            total=total,
            mean=marginal,
            centre=centre,
            axis=np.r_[axis, L * L],
            size=np.r_[panel, 0],
            fail=np.r_[fail, 0.0],
            descriptive=dict(
                weight=key,
                documents=int(np.unique(d).size),
                members=len(idx),
                exposures=int(count.sum()),
                exposures_weak=neg.sum(),
                global_weak=centre,
                links=len(axis),
                directed=int(panel.sum()),
                opposed=fail.sum(),
            ),
        )
    return out


def lookup(b, anchor, items):
    code = anchor * L + items
    index = np.searchsorted(b.axis, code)
    ok = b.axis[index] == code
    direct = b.size[index] * ok
    weak = b.fail[index] * ok
    m = b.mean[items]
    D = direct + A
    prob = (weak + A * m) / D
    var = prob * (1 - prob) / (D + 1) + (A / D) ** 2 * m * (1 - m) / (b.total[items] + A + 1)
    assert ((prob > 0) & (prob < 1)).all() and (var > 0).all()
    return prob, var, direct, weak


def decide(b, anchor, inside, offer, old, new, eligible):
    before, v0, d0, w0 = lookup(b, anchor, old)
    after, v1, d1, w1 = lookup(b, anchor, new)

    def gap(x, y):
        return (x * offer).sum(1) - (y * inside).sum(1)

    slack = np.sqrt((v1 * offer).sum(1) + (v0 * inside).sum(1))
    benefit = gap(after, before)
    upper = np.where(offer, after + np.sqrt(v1), 0).max(1) < 0.5
    above = np.where(offer, after, 0).max(1)
    absolute = above < 0.5
    relative = gap(logit(after), logit(before)) < 0
    established = ((d1 > 0) | ~offer).all(1)
    unlikely = (((w0 > 0) & (2 * w0 >= d0)) & inside).any(1)
    gates = {
        'slack': absolute & (benefit < slack),
        'mean': absolute & (benefit < 0),
        'bound': upper,
        'worst': absolute & (above < np.where(inside, before, 0).max(1)),
        'population': above < b.centre,
        'direct_rescue': absolute & (relative | unlikely),
        'direct_support': absolute & (relative | established),
        'absolute': absolute,
        'relative': relative,
    }
    return {key: eligible & gate for key, gate in gates.items()}


def choices(bank, mapped, s, c, eligible):
    common = s[:, :, None] == c[:, None, :]
    inside = ~common.any(2)
    offer = ~common.any(1)
    assert np.array_equal(inside.sum(1), offer.sum(1))
    anchor = s[np.arange(len(s)), (~inside).argmax(1)]
    assert ((~inside).any(1) & offer.any(1) & (mapped[anchor] != p.PROTEINS))[eligible].all()
    anchor = mapped[anchor][:, None].astype('i8')
    decisions = {}
    for key, b in bank.items():
        results = decide(b, anchor, inside, offer, mapped[s], mapped[c], eligible)
        decisions.update({key + '_' + k: m for k, m in results.items()})
    for name in ['slack', 'mean', 'bound', 'absolute', 'relative']:
        decisions['both_' + name] = decisions['report_' + name] & decisions['paper_' + name]
    return decisions
