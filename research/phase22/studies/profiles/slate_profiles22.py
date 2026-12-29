"""D-only molecule and report-cluster evidence. No application supervision."""

import gc

import numpy as np

import domain_profiles22 as d

K = 24
W = 32
OUT = d.ACTIVE / 'features'
SIGNATURE = ('slate_profiles22.py',)
STAGES = ('first', 'extend')


def maps(a):
    path = d.old.N / 'fields' / (a.stage + '.json')
    doc = d.get(d.guard(path, d.LOCAL[a.stage]))
    assert not doc['uses_application_labels'] and doc['refit_stage'] == a.stage
    paths = (
        [d.old.C / f'D/fit/d_{i:06d}.npz' for i in range(0, a.n, 256)]
        if a.stage == d.FIT
        else [d.old.C / 'clean100/near.npz']
    )
    indices = []
    values = []
    for path in paths:
        key = path.relative_to(d.old.R).as_posix()
        z = d.old.read(d.guard(path, doc['inputs'][key]), 'index', 'sim')
        indices.append(z['index'])
        values.append(z['sim'])
    ids = np.concatenate(indices)
    s = np.concatenate(values)
    assert ids.shape == s.shape == (a.n, 224) and ids.min() >= 0 and ids.max() < a.ref.shape[0]
    for sl in (slice(0, 192), slice(192, None)):
        assert (np.diff(np.sort(ids[:, sl], axis=1), axis=1) > 0).all()
        assert (np.diff(s[:, sl], axis=1) <= 0).all()
    assert 0 <= s.min() and s.max() <= 1.0001
    return ids, s


def expand(ids, extra):
    prefix = ids[:, :K]
    scope = np.zeros(extra.shape, 'i1')
    for lo in range(0, len(ids), 256):
        part = slice(lo, lo + 256)
        same = extra[part, :, None] == ids[part, None, :]
        scope[part] = same.any(2) + same[:, :, :K].any(2).astype('i1')
    # First new labels, then already nominated labels outside the first 24.
    pos = np.argsort(scope, axis=1, kind='stable')[:, : W - K]
    assert np.take_along_axis(scope, pos, axis=1).max() <= 1
    append = np.take_along_axis(extra, pos, axis=1)
    choices = np.concatenate((prefix, append), axis=1)
    assert choices.shape == (len(ids), W) and np.all(np.diff(np.sort(choices, axis=1), axis=1) > 0)
    return choices, pos, np.take_along_axis(scope, pos, axis=1) == 0


def blocks(history, candidates, ids, s):
    # Two searches on the same D reference. Treat each list separately.
    n, k = candidates.shape
    z = {}

    def append(name, arr):
        assert name not in z
        z[name] = np.broadcast_to(arr, (n, k)).astype('f')

    for label, sl in [('mix', slice(0, 192)), ('first', slice(192, None))]:
        lig = ids[:, sl]
        sim = s[:, sl]
        r = history[lig.ravel()]
        b = len(sim[0])
        rank = np.repeat(np.arange(n * b), np.diff(r.indptr))
        match = r.indices[:, None] == candidates[rank // b]
        x = np.zeros((n * b, k), 'f')
        idx, j = np.where(match)
        x[rank[idx], j] = 1.0
        x = x.reshape(n, b, k)
        degree = np.diff(r.indptr).reshape(n, b).astype('f')

        def collect(weight):
            return np.einsum('ij,ijk->ik', weight, x)

        peak = (sim[:, :, None] * x).max(1)
        count = x.sum(1)
        same = label + '_'
        append(same + 'power', sim[:, :1])
        append(same + 'peak', peak)
        append(same + 'gap', sim[:, :1] - peak)
        append(same + 'logarithm', np.log1p(count))
        append(same + 'near', x[:, :8].sum(1))
        append(same + 'wide', collect((degree >= 5).astype('f')))
        append(same + 'solo', collect((degree == 1).astype('f')))
        append(same + 'opportunities', collect(np.log1p(degree)) / np.maximum(1, count))
        for p in (3, 12):
            w = sim**p
            normed = w / np.maximum(w.sum(1, keepdims=True), 1.0e-12)
            append(same + 'mass' + str(p), collect(normed))
            if p == 12:
                append(same + 'discount', collect(normed / degree))
                append(same + 'broad', collect(normed * (degree >= 5)))
                append(same + 'profile', np.sum(normed * np.log1p(degree), axis=1, keepdims=True))
        # A direct sparse reconstruction on one receptor per chunk.
        key = candidates[0, -1]
        correct = np.asarray(r[:b, key].toarray()).ravel()
        np.testing.assert_array_equal(x[0, :, -1], correct)
    return z


def structural(a, choices, idx, sim):
    degree = np.diff(a.ref.indptr)
    good = degree >= 5
    high = np.bincount(a.ref[good].indices, minlength=len(a.axis))
    total = a.freq[choices]
    features = {
        'local_frequency': np.log1p(total).astype('f'),
        'local_breadth': ((high[choices] + 1.0) / (total + 8.0)).astype('f'),
        'local_prefix': np.broadcast_to(np.arange(choices.shape[1]) < K, choices.shape).astype('f'),
    }
    for lo in range(0, a.n, 64):
        part = slice(lo, lo + 64)
        z = blocks(a.ref, choices[part], idx[part], sim[part])
        for field, v in z.items():
            name = 'local_' + field
            if lo == 0:
                features[name] = np.empty(choices.shape, 'f')
            features[name][part] = v
    weight = features['local_mix_mass12'] + 0.5 * features['local_first_mass12']
    features['local_relative'] = weight / np.maximum(weight.max(1, keepdims=True), 1.0e-8)
    return features


def network(inputnet, pos, unseen):
    p = np.concatenate((inputnet.score[:, :K], np.take_along_axis(inputnet.extra_mass, pos, axis=1)), axis=1)
    seen = np.concatenate((inputnet.supported[:, :K], np.ones(pos.shape, bool)), axis=1)
    new = np.concatenate((np.zeros((len(p), K), 'f'), unseen.astype('f')), axis=1)
    out = {}

    def add(name, v):
        out['profile_' + name] = np.broadcast_to(v, p.shape).astype('f')

    add('mass', p)
    add('active', seen)
    add('new', new)
    add('relative', p / p.max(1, keepdims=True).clip(1.0e-12))
    add('total', p.sum(1, keepdims=True))
    add('count_single', inputnet.probability[:, :1])
    add('count_multi', inputnet.probability[:, 2:3])
    return out


def transfer(history, candidates, weight):
    # Each donor spreads one unit per source target, including broad-screen ligands.
    fields = {}
    n, k = candidates.shape
    degree = np.diff(history.indptr)
    for floor, tag in [(2, 'all'), (5, 'broad')]:
        selected = history[degree >= floor].astype('f')
        counts = np.bincount(selected.indices, minlength=history.shape[1])
        w = (1.0 / (np.diff(selected.indptr) - 1)).astype('f')
        graph = (selected.T @ selected.multiply(w[:, None])).tocsr()
        graph.setdiag(0.0)
        graph.eliminate_zeros()
        graph.sort_indices()
        size = np.asarray(graph.sum(1)).ravel()
        np.testing.assert_allclose(size, counts, rtol=2.0e-5, atol=2.0e-4)
        assert not graph.diagonal().any()
        assert np.isfinite(graph.data).all() and graph.data.min() > 0.0
        # Direct comparison for the most frequent target's strongest edge.
        q = int(np.argmax(counts))
        t = int(graph[q].argmax())
        assert q != t
        both = selected[:, q].multiply(selected[:, t]).tocoo().row
        assert abs(w[both].sum(dtype='d') - float(graph[q, t])) < 0.02
        direction = 'graph_' + tag + '_'
        for lo in range(0, n, 64):
            sl = slice(lo, lo + 64)
            historical = candidates[sl, :K]
            all_ids = candidates[sl]
            a, b = np.broadcast_arrays(historical[:, :, None], all_ids[:, None, :])
            raw = np.asarray(graph[a.ravel(), b.ravel()]).reshape(a.shape)
            assert not raw[:, np.arange(K), np.arange(K)].any()
            marginal = raw / (counts[historical][:, :, None] + 1.0)
            scale = weight[sl, :, None]
            own = np.concatenate((weight[sl], np.zeros((len(all_ids), k - K), 'f')), axis=1)
            size = scale.sum(1) - own
            offered = (scale * marginal).sum(1)
            z = offered / np.maximum(size, 1.0e-7)
            values = dict(
                flow=offered,
                max=(scale * marginal).max(1),
                mean=z,
                count=(raw > 0).sum(1),
                strength=np.log1p(raw.sum(1)),
                specific=z * (len(w) + 1.0) / (counts[all_ids] + 1.0),
            )
            for name, v in values.items():
                key = direction + name
                if lo == 0:
                    fields[key] = np.empty((n, k), 'f')
                fields[key][sl] = v
        d.old.log(tag, 'pairs', graph.nnz, 'profiles', len(w))
        del graph, selected
        gc.collect()
    return fields


def prepare(stage, variant):
    assert d.lib.FRESH
    assert stage in (d.FIT, d.APPLY) and variant in STAGES
    a = d.panel(stage)
    source = d.check_remote() if variant == 'extend' else None
    OUT.mkdir(exist_ok=True, parents=True)
    name = variant + '_' + stage
    receipt = OUT / (name + '.json')
    snapshot = receipt.with_suffix('.npz')
    parent = dict(
        stage=stage,
        variant=variant,
        source=d.sources(*SIGNATURE),
        historical=d.LOCAL[stage],
        dimensions=list(a.ref.shape),
        support=int(a.ref.nnz),
        remote=source,
        probe_outcomes=False,
    )
    if receipt.exists():
        info = d.get(receipt)
        assert info['inputs'] == parent
        d.guard(snapshot, info['packet'])
        d.old.log('verified', name)
        return
    idx, sim = maps(a)
    if variant == 'extend':
        net = d.forecast(stage, 'masked')
        choices, pos, unseen = expand(a.ids, net.extra)
        additions = network(net, pos, unseen)
    else:
        choices = a.ids[:, :K].copy()
        additions = {}
        unseen = np.zeros((a.n, 0), bool)
    fields = structural(a, choices, idx, sim)
    if variant == 'extend':
        fields.update(additions)
        seed = fields['local_mix_mass12'][:, :K] + 0.5 * fields['local_first_mass12'][:, :K]
        fields.update(transfer(a.ref, choices, seed))
    matrix = np.stack(list(fields.values()), axis=-1)
    assert matrix.dtype == np.float32 and np.isfinite(matrix).all()
    names = np.array(list(fields))
    np.testing.assert_array_equal(choices[:, :K], a.ids[:, :K])
    labels = d.targets(d.reference_truth(a), choices) if stage == d.FIT else np.empty((0, 0), 'i1')
    assert labels.shape == (choices.shape if stage == d.FIT else (0, 0))
    d.old.save(snapshot, slate=choices, labels=labels, fields=matrix, names=names, unseen=unseen, proximity=sim[:, 0])
    d.old.js(
        receipt,
        dict(
            inputs=parent,
            packet=d.sha(snapshot),
            population=a.n,
            mask=d.sig(unseen),
            candidates=d.sig(choices),
            features=list(fields),
            true_extensions=int(unseen.sum()),
        ),
    )
    d.old.log('prepared', name, matrix.shape, 'new nominees', int(unseen.sum()), 'digest', d.sha(receipt))


if __name__ == '__main__':
    import argparse

    cli = argparse.ArgumentParser()
    cli.add_argument('variant', choices=STAGES)
    cli.add_argument('--stage', choices=[d.FIT, d.APPLY, 'both'], default='both')
    args = cli.parse_args()
    with d.old.threadpool_limits(1):
        for stage in (d.FIT, d.APPLY) if args.stage == 'both' else (args.stage,):
            prepare(stage, args.variant)
            gc.collect()
