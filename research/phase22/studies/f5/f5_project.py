"""Protein-conditioned transport of observed and sampled chemical profiles.

For every protein represented in training, use exact delete-one-coordinate
ridge weights. A position represents the entire protein and all its pairs.
For unrepresented proteins the same coefficients condition on the full
training panel. Only training pairs can supply a label. Drugs may recur.
"""

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import csr_matrix

from f5_data import TR, log, mats, pack, packet


def delete_one(K, training, ridge):
    n = len(training)
    # The full inverse, followed by the exact one-column deletion identity.
    C = K[np.ix_(training, training)].astype('d')
    C = (C + C.T) * 0.5
    C.flat[:: n + 1] += ridge
    factor = cho_factor(C, lower=True, check_finite=True)
    inv = cho_solve(factor, np.eye(n), check_finite=False)
    W = K[:, training].astype('d') @ inv
    W[training] = -inv / inv.diagonal()[:, None]
    W[training, np.arange(n)] = 0
    assert not W[training, np.arange(n)].any()
    residual = []
    for i in (0, n // 2, n - 1):
        keep = np.arange(n) != i
        truth = K[training[i], training[keep]]
        direct = cho_solve(cho_factor(C[np.ix_(keep, keep)], lower=True), truth)
        residual.append(float(np.max(np.abs(direct - W[training[i], keep]))))
    # Gram matrices can have single precision row asymmetry before symmetrising.
    assert max(residual) < 1e-5, residual
    return W.astype('f'), residual


def gather(W, M, t, d):
    out = np.empty(len(t), 'f')
    for i in range(0, len(t), 320):
        sl = slice(i, i + 320)
        out[sl] = np.einsum('ij,ij->i', W[t[sl]], M[d[sl]])
    return out


def construct():
    d, t, g, y = packet()
    train = np.unique(t[:TR])
    r = np.searchsorted(train, t[:TR])
    d0 = d[:TR]
    C, P = mats()
    log('input ready', len(train))
    # All prevalence and degree controls in this file are per donor protein.
    incidence = [
        csr_matrix((np.ones(int(np.sum(y == s)), 'f'), (r[y == s], d0[y == s])), shape=(len(train), len(C)))
        for s in (1, 0)
    ]
    counts = np.stack([np.asarray(H.sum(1)).ravel() for H in incidence])
    weights = {}
    diagnostics = {}
    features = {}
    groups = {}

    def put(group, key, values):
        name = group + '_' + key
        assert name not in features
        features[name] = values
        groups.setdefault(group, []).append(name)

    for key, design, ridge in [
        ('blend', P['blend'], 0.58),
        ('language', P['lang'], 0.25),
        ('residue', P['residue'], 0.10),
        ('alignment', P['sw'], 0.12),
        ('mix', 0.48 * P['sw'] + 0.27 * P['seq'] + 0.25 * P['lang'], 0.10),
    ]:
        k = 0.6 * design + 0.4 * design**2 if key not in ('blend', 'language') else design
        k = ((k + k.T) * 0.5).astype('f')
        weights[key], diagnostics[key] = delete_one(k, train, ridge)
        log('projection', key, 'error', max(diagnostics[key]))
    for key, pow0 in [('blend', 2), ('residue', 5), ('lang', 8), ('context', 4)]:
        a = P[key][:, train].copy()
        a[train, np.arange(len(train))] = 0.0
        a = a**pow0
        weights[key + '_smooth'] = a / a.sum(1).clip(0.001)[:, None]
    for name, W in weights.items():
        assert np.isfinite(W).all() and not W[train, np.arange(len(train))].any()
        pos = np.maximum(W, 0)
        put(name, 'concordance', W.sum(1)[t])
        put(name, 'squared', (W * W).sum(1)[t])
        put(name, 'positives', pos.sum(1)[t])
        put(name, 'max', W.max(1)[t])
        put(name, 'min', W.min(1)[t])
        for k, a in enumerate(counts):
            for op, channel in [('raw', a), ('log', np.log1p(a)), ('inverse', 1 / (a + 1))]:
                put(name, f'{op}_{k}', (W @ channel)[t])
        odds = np.log((counts[0] + 0.5) / (counts[1] + 0.5))
        put(name, 'degree_odds', (W @ odds)[t])
        put(name, 'degree_abs', (W @ np.abs(odds))[t])
        put(name, 'degree_pos', (pos @ odds)[t])
    # D transforms belong to one supplied structure and historical training ligands.
    # No column contains statistics of another submitted pair.
    for column in ('exact', 'close', 'broad', 'positive_profile', 'contrast'):
        log('profiles', column)
        scores = {}
        if column != 'exact':
            if column == 'close':
                chem = C**5
            elif column == 'broad':
                chem = C**2
            elif column == 'contrast':
                chem = (C - 0.115) ** 3
            else:
                chem = np.sqrt(C) ** 3
            # Keep exact molecular information in its own field.
            if column in ('close', 'contrast'):
                np.fill_diagonal(chem, 0.0)
        for k, H in enumerate(incidence):
            if column == 'exact':
                Z = H.toarray()
            else:
                Z = H @ chem
            if column == 'positive_profile':
                Z /= np.sqrt(1 + counts[k])[:, None]
            U = np.ascontiguousarray(Z.T)
            assert U.shape == (len(C), len(train))
            for name, W in weights.items():
                q = gather(W, U, t, d)
                put(name, column + str(k), q)
                if k == 1:
                    pos = scores[name]
                    put(name, column + '_delta', pos - q)
                    put(name, column + '_contrast', (pos - q) / (0.04 + np.abs(q) + np.abs(pos)))
                else:
                    scores[name] = q
            del U, Z
        if column != 'exact':
            del chem
    log('pack', len(features))
    return pack(features)
