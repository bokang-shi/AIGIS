"""Training-only graph support for a simultaneously unfamiliar drug and protein."""

from pathlib import Path
import os, sys
import numpy as np
from scipy.special import expit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(os.environ.get('GRAPH_CODE', HERE.parent / 'km_held')).resolve()))
import swap_graph22 as move
import path_fields22 as paths

AXES = {
    'bindingdb': '38f8cc7deba28e89a042bb090648743e542a3c3819e5962a27050875d541da5a',
    'biosnap': '7ce137c843c5962ea461bed9c8617c8cf047dd5b6264b3b55dee3a7e8ea60c57',
}
FINGERPRINT = dict(drug_fp=0.54, drug_raw=0.115, drug_middle=0.115, drug_end=0.115, drug_graph=0.115)
ALIGNMENT = dict(prot_local=0.55, bio_domain=0.30, pair_tr=0.15)
VISION = dict(drug_fp=0.55, drug_raw=0.15, drug_graph=0.15, drug_middle=0.15)
BIOLOGY = dict(
    prot_local=0.28,
    pair_tr=0.12,
    prot_esm=0.18,
    prot_protbert=0.10,
    bio_domain=0.16,
    bio_molecular=0.08,
    bio_pathway=0.04,
    bio_cavity=0.04,
)
NAMES = sorted(set(FINGERPRINT) | set(ALIGNMENT) | set(VISION) | set(BIOLOGY))
for channel in (FINGERPRINT, ALIGNMENT, VISION, BIOLOGY):
    assert abs(sum(channel.values()) - 1) < 1e-9
PACKS = ('static', 'relative')
VARIANTS = ('chemical', 'protein', 'marginal', 'direct', 'positive', 'negative', 'all', 'swapped', 'short', 'late_null')
WIDTH = {
    'chemical': 4,
    'protein': 4,
    'marginal': 20,
    'direct': 36,
    'positive': 34,
    'negative': 34,
    'all': 68,
    'swapped': 68,
    'short': 44,
    'late_null': 68,
}
SEED = 4762117
BLOCK = 72
e = paths.e
c = paths.c


def similarity(views, which, query, source):
    assert not np.intersect1d(query, source).size
    fwd = []
    if which == 'chemical':
        first, second = FINGERPRINT, VISION
    else:
        assert which == 'protein'
        first, second = ALIGNMENT, BIOLOGY
    point = np.ix_(query, source)
    for weights, adaptive in [(first, False), (second, True)]:
        values = np.zeros((len(query), len(source)), 'f')
        for key, factor in weights.items():
            a = views[key][point].astype('f')
            assert np.isfinite(a).all()
            if adaptive:
                # Per-query normalisation sees only the eligible reference endpoints.
                a -= a.mean(1, keepdims=True)
                a /= np.maximum(a.std(1, keepdims=True), 0.01)
                a = np.clip(a, -4, 8)
            else:
                np.clip(a, 0, 1, out=a)
            values += factor * a
        if adaptive:
            values = expit(0.85 * (values - 1.5))
        fwd.append(values)
    return fwd


def partition(z, bank, query):
    assert not np.intersect1d(bank, query).size
    for k in ('drug', 't', 'dc', 'tc'):
        assert not np.intersect1d(z[k][bank], z[k][query]).size
    return tuple(np.unique(z[key][rows], return_inverse=True) for key in ('drug', 't') for rows in (bank, query))


def geometry(x, z, d, t, dx, tx, order):
    md, ld = np.unique(d, return_inverse=True)
    mt, rt = np.unique(t, return_inverse=True)
    ld = ld.ravel()
    rt = rt.ravel()
    left = paths.Relation(ld, rt, len(md), len(mt))
    right = paths.Relation(ld, rt[order], len(md), len(mt))
    np.testing.assert_array_equal(left.d, right.d)
    np.testing.assert_array_equal(left.t, right.t)
    assert len(left.w) == len(right.w)
    v = np.empty((len(dx), 58), 'f')
    for begin in range(0, len(dx), BLOCK):
        span = slice(begin, begin + BLOCK)
        a = x[np.ix_(dx[span], md)]
        b = z[np.ix_(tx[span], mt)]
        paired = e.powered(a[:, ld].copy(), b[:, rt].copy(), None, order)
        extended = paths.evaluate(a.T.astype('d'), b.T.astype('d'), left, right)
        v[span] = np.column_stack((paired.reshape(len(a), -1), extended.reshape(len(a), -1)))
    # Exact ties for a repeated molecule or protein in a receiving rectangle.
    for power, index in zip(paths.POWERS, (20, 39), strict=True):
        for values, cols, row, weights, slot in [(x, md, dx, left.d, index), (z, mt, tx, left.t, index + 1)]:
            density = np.log1p((values[:, cols].astype('d') ** power) @ weights)
            np.testing.assert_allclose(density[row], v[:, slot], rtol=2e-6, atol=1e-7)
            v[:, slot] = density[row]
    assert np.isfinite(v).all()
    return v


def context(z, views, bank, trial, key):
    # Pair identifiers are exactly the archived numerical IDs. The coarser
    # cluster labels enter the omission test, never the learner.
    (d, di), (qd, iq), (t, ti), (qt, it) = partition(z, bank, trial)
    y = z['y'][bank].astype('i4')
    assert set(np.unique(y)) == {0, 1}
    graph = {'d': z['drug'][bank], 'g': z['drug'][bank], 't': z['t'][bank], 'y': y}
    ix = np.arange(len(y))
    assert not move.conflicts(graph, ix).any()
    order, proof = move.sample(graph, ix, key, SEED)
    assert all(u['accepted'] > 0 for u in proof['gates'])
    a = similarity(views, 'chemical', qd, d)
    b = similarity(views, 'protein', qt, t)
    out = np.empty((len(trial), 2, 2, 58), 'f')
    for h in (0, 1):
        keep = y == h
        for policy in range(2):
            out[:, policy, h] = geometry(
                a[policy], b[policy], di.ravel()[keep], ti.ravel()[keep], iq.ravel(), it.ravel(), order[h]
            )
    stamp = dict(
        key=list(map(int, key)),
        train=c.vector(bank),
        apply=c.vector(trial),
        train_labels=c.vector(y),
        rows=len(y),
        positive=int(y.sum()),
        score_rows=len(trial),
        ligands=len(d),
        receptors=len(t),
        values=c.vector(out),
        plan=proof['plan'],
        gates=proof['gates'],
        trace=proof['trace'],
        turnover=[row for row in proof['turnover'] if row['unit'] == 'molecule'],
    )
    return out, stamp


def design(material, variant):
    assert material.ndim == 3 and material.shape[1:] == (2, 58) and variant in VARIANTS
    x = material
    if variant == 'positive':
        x = x[:, 1:]
    if variant == 'negative':
        x = x[:, :1]
    direct = x[..., :20].reshape(*x.shape[:2], 4, 5)
    path = x[..., 20:].reshape(*x.shape[:2], 2, 19)
    one = {'chemical': [], 'protein': [], 'marginal': [0], 'swapped': [0, 2, 4]}.get(variant, [0, 1, 3])
    selection = {
        'chemical': [0],
        'protein': [1],
        'marginal': [0, 1, 2],
        'direct': [0, 1, 2],
        'short': [0, 1, 2, 3, 4],
        'swapped': [0, 1, 2, 11, 12, 13, 14, 15, 16, 17, 18],
        'late_null': [0, 1, 2, 3, 4, 13, 14, 15, 16, 17, 18],
    }.get(variant, list(range(11)))
    blocks = []
    for article, columns in ((direct, one), (path, selection)):
        if columns:
            blocks.append(np.take(article, columns, axis=-1).reshape(len(x), -1))
    result = np.ascontiguousarray(np.column_stack(blocks), 'f')
    assert result.shape == (len(x), WIDTH[variant]) and np.isfinite(result).all(), (
        variant,
        result.shape,
        WIDTH[variant],
    )
    return result
