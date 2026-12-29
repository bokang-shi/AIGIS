"""Train-only report and sampled non-report neighbourhoods. Receiver protein always excluded."""

from types import SimpleNamespace
import numpy as np
import support_packet22 as cfg

K = cfg.K
FAMILIES = ('identity', 'joint', 'chemistry', 'semantic')
TOKENS = (
    *cfg.NAMES,
    'chemical',
    'biological',
    'semantic',
    'exact',
    'alias',
    'joint',
    'semantic_product',
    'log_ligand_positive',
    'log_ligand_sampled',
    'log_protein_positive',
    'log_protein_sampled',
    'ligand_balance',
    'protein_balance',
)
SUMMARY = (
    'log_exact',
    'log_alias',
    'exact_density',
    'best',
    'next_best',
    'gap',
    'third',
    'mean_top',
    'concentration',
    'tail',
    'spread',
)
WIDTH = 3 + len(FAMILIES) * (len(SUMMARY) - 3)


def inventory(block, kernels):
    n = len(block.y)
    nd, nt = len(kernels['chemical']), len(kernels['biological'])
    assert block.d.max() < nd and block.t.max() < nt
    assert n <= len(block.d) and n >= 2 * K and set(block.y.tolist()) == {0.0, 1.0}
    cells = np.zeros((2, nd, nt), 'i2')
    np.add.at(cells, ((1.0 - block.y).astype('i4'), block.d[:n], block.t[:n]), 1)
    by_d = cells.sum(2, dtype='i4')
    by_t = cells.sum(1, dtype='i4')
    assert cells.sum() == n and cells.min() >= 0
    return SimpleNamespace(cells=cells, by_d=by_d, by_t=by_t)


def select(x, valid, ref):
    ranking = np.where(valid, x, np.float32(-1.0))
    # Break boundary ties by training position, never by the number or class of excluded rows.
    threshold = -np.partition(-ranking, K - 1, axis=1)[:, K - 1]
    rows, cols = np.nonzero(valid & (ranking >= threshold[:, None]))
    order = np.lexsort((ref[cols], -ranking[rows, cols], rows))
    rows, cols = rows[order], cols[order]
    count = np.bincount(rows, minlength=len(x))
    slot = np.arange(len(rows)) - (np.cumsum(count) - count)[rows]
    ix = slot < K
    keep = np.arange(K)[None, :] < count[:, None]
    pos = np.zeros(keep.shape, 'i4')
    top = np.zeros(keep.shape, 'f')
    pos[rows[ix], slot[ix]] = cols[ix]
    top[rows[ix], slot[ix]] = ranking[rows[ix], cols[ix]]
    return ref[pos], keep, top


def summarize(top, valid):
    amount = np.maximum(valid.sum(1), 1).astype('f')
    best = top[:, 0]
    second = top[:, 1]
    mu = top.sum(1) / amount
    energy = np.square(top).sum(1)
    density = energy / (np.square(top.sum(1)) + 1e-6)
    spread = np.sqrt(np.maximum(0.0, energy / amount - mu**2))
    return [best, second, best - second, top[:, 2], mu, density, top[:, -1], spread]


def candidates(block, kernels, rows, side):
    reference = np.flatnonzero(block.y == side)
    dx, tx, gx = block.d[rows, None], block.t[rows, None], block.g[rows, None]
    dr, tr, gr = block.d[reference], block.t[reference], block.g[reference]
    legal = tx != tr
    alias = (gx == gr) & legal
    exact = (dx == dr) & legal
    assert not (exact & ~alias).any() and len(reference) >= K
    cross = legal & ~alias
    drug = kernels['chemical'][dx, dr]
    receptor = kernels['biological'][tx, tr]
    language = kernels['semantic'][tx, tr]
    same = exact.sum(1)
    identical = alias.sum(1)
    report = [np.log1p(same), np.log1p(identical), same / np.maximum(identical, 1)]
    indices = []
    masks = []
    for family in FAMILIES:
        if family == 'identity':
            v, accept = receptor, alias
        elif family == 'joint':
            v, accept = drug * receptor, cross
        elif family == 'chemistry':
            v, accept = drug**3 * (0.04 + receptor), cross
        elif family == 'semantic':
            v, accept = drug * language**4, cross
        ids, observed, values = select(v, accept, reference)
        assert (block.y[ids[observed]] == side).all() and (ids < len(block.y)).all()
        assert ((block.t[ids] != tx) | ~observed).all()
        assert (((block.g[ids] == gx) == (family == 'identity')) | ~observed).all()
        report.extend(summarize(values, observed))
        indices.append(ids)
        masks.append(observed)
    return np.stack(indices, axis=1), np.stack(masks, axis=1), np.column_stack(report).astype('f')


def tokens(block, kernels, counts, rows, index, valid):
    left = block.d[rows, None, None, None]
    question = block.t[rows, None, None, None]
    d = block.d[index]
    t = block.t[index]
    assert ((question != t) | ~valid).all()
    parts = []
    for name in (*cfg.NAMES, 'chemical', 'biological', 'semantic'):
        x = kernels[name][left, d] if name.startswith('c') else kernels[name][question, t]
        parts.append(x)
    same = left == d
    alias = block.g[rows, None, None, None] == block.g[index]
    parts.extend([same, alias, parts[12] * parts[13], parts[12] * parts[14] ** 4])
    # The donor's molecule history must not expose any labels on the receiver.
    freq = counts.by_d[:, d] - counts.cells[:, d, question]
    size = counts.by_t[:, t]
    assert freq.min() >= 0
    parts.extend(
        [
            np.log1p(freq[0]),
            np.log1p(freq[1]),
            np.log1p(size[0]),
            np.log1p(size[1]),
            np.log((freq[0] + 0.5) / (freq[1] + 0.5)),
            np.log((size[0] + 0.5) / (size[1] + 0.5)),
        ]
    )
    assert len(parts) == len(TOKENS)
    out = np.stack(parts, axis=-1).astype('f')
    out[~valid] = 0
    return out


def build(block, kernels, batch=192):
    n = len(block.d)
    shape = (n, 2, len(FAMILIES), K)
    observed = np.empty(shape, dtype=bool)
    x = np.empty((*shape, len(TOKENS)), 'f')
    meta = np.empty((n, 2, WIDTH), 'f')
    donors = np.empty(shape, 'i4')
    stats = inventory(block, kernels)
    for start in range(0, n, batch):
        rows = np.arange(start, min(start + batch, n))
        for j, side in enumerate((1, 0)):
            index, valid, summary = candidates(block, kernels, rows, side)
            donors[rows, j] = index
            observed[rows, j] = valid
            meta[rows, j] = summary
        x[rows] = tokens(block, kernels, stats, rows, donors[rows], observed[rows])
    assert np.isfinite(x).all() and np.isfinite(meta).all()
    donors[~observed] = -1
    return SimpleNamespace(x=x, mask=observed, z=meta, donors=donors)


def standards(record, n):
    assert 1 <= n <= len(record.x)
    stats = {}
    for key, field, w in [('x', record.x[:n], record.mask[:n]), ('z', record.z[:n], np.ones(n, bool))]:
        if key == 'x':
            profiles = []
            spread = []
            for i in range(len(FAMILIES)):
                rows = field[:, :, i][w[:, :, i]]
                stats0 = rows.mean(0, dtype='d') if len(rows) else np.zeros(field.shape[-1])
                sd = rows.std(0, dtype='d') if len(rows) else np.ones(field.shape[-1])
                profiles.append(stats0)
                spread.append(sd)
            mean = np.asarray(profiles, dtype='f')[:, None, :]
            scale = np.maximum(np.asarray(spread, dtype='f')[:, None, :], 0.04)
        else:
            mean = field.mean((0, 1), dtype='d').astype('f')
            scale = np.maximum(field.std((0, 1), dtype='d').astype('f'), 0.02)
        stats[key + '_mean'] = mean
        stats[key + '_sd'] = scale
    return stats


def standardize(record, stats):
    for key in ('x', 'z'):
        data = getattr(record, key)
        data -= stats[key + '_mean']
        data /= stats[key + '_sd']
        np.clip(data, -8.0, 8.0, out=data)
    record.x[~record.mask] = 0.0
    assert np.isfinite(record.x).all() and np.isfinite(record.z).all()


def descriptor(record):
    return dict(
        tokens=list(TOKENS),
        channels=list(FAMILIES),
        neighbours=K,
        token_digest=cfg.sig(record.x),
        summary_digest=cfg.sig(record.z),
        donor_digest=cfg.sig(record.donors),
        token_counts=record.mask.sum(axis=(0, 3)).tolist(),
    )
