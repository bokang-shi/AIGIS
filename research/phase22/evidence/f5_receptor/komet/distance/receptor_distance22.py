"""Re-read the sealed F5 graph study by historical receptor similarity. No fitting or model selection."""

from pathlib import Path
import argparse, csv, json, hashlib
import numpy as np

METHODS = ('Komet', 'B_both_full', 'graph_walk', 'dual_walk')
GROUP = ('below_015', '015_to_below_045', '045_or_above')
BUDGET = 1629
N, V, BATCH, SEED = 5340, 2768, 16, 972551
MEASURES = (
    'auc',
    'ap',
    'threshold_calls',
    'threshold_reports',
    'threshold_recall',
    'global_calls',
    'global_reports',
    'local_proportional',
    'local_reference',
    'local_graph',
)
ALL_METRICS = MEASURES + tuple('at_' + name for name in METHODS)
PINS = {
    'lock': 'd01542623d1692bf11f2c1c4fdb348c8cf934f6bd6bafad14aa475abe39861be',
    'scores': '0910e1303508a9342fea11170870cb68e6501cd97e669a2ed3ddb3572f9c9897',
    'strata': '8d6a37a93e867f746ec7c412e8a301e407e425bd075a57bcce2a0fe81adc8be6',
    'core': '893e4af0048a69c0ab224d7ac7db8f241340626a6bcda7d0ccb83dce00bc76f1',
    'review': '595de5f51b82dc61e6627fdb6206043a246bad1b5b2c4ddf5771224e464d43c3',
    'subgroups': '7888e572bb25c236cbe4c5595b255e9936fda6ce300c33ed6f59a36f9d0fc16d',
    'summary': '8e8fbb2e3ae260ef47254b006835e49a3ecd82d4fc2994555c8f2f3304836714',
}


def sha(path):
    with path.open('rb') as fp:
        return hashlib.file_digest(fp, 'sha256').hexdigest()


def content(path):
    with path.open('r', encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f, delimiter='\t'))


def inputs(graph, strata, core, review):
    files = {
        'lock': graph / 'locked/lock.json',
        'scores': graph / 'locked/scores.npz',
        'strata': strata,
        'core': core / 'protein.npz',
        'review': review / 'test.csv',
        'subgroups': graph / 'public/subgroups.tsv',
        'summary': graph / 'public/summary.tsv',
    }
    for key in ('lock', 'scores', 'strata', 'core', 'subgroups', 'summary'):
        assert sha(files[key]) == PINS[key], key
    meta = json.loads(files['lock'].read_bytes())
    assert (
        meta['out'] == PINS['scores'] and not meta['reviewed'] and meta['application'] == N and meta['validation'] == V
    )
    idx = [meta['names'].index(k) for k in METHODS]
    with np.load(files['scores'], allow_pickle=False) as a:
        scores = a['scores'][V:, idx]
        flags = a['flags'][idx, V:].T
        np.testing.assert_array_equal(scores >= a['cut'][idx], flags)
        ref = a['weights'][idx, 0, :]
    with np.load(files['strata'], allow_pickle=False) as a:
        label = a['affinity'][-N:].ravel()
        np.testing.assert_array_equal(label, np.digitize(a['nearest'][-N:], [0.15, 0.45]))
    with np.load(files['core'], allow_pickle=False) as a:
        drug = a['connect'][a['drug'][-N:]].ravel()
        protein = a['t'][-N:].ravel()
    assert len(np.unique(drug)) == 2882 and len(np.unique(protein)) == 436
    assert [int((label == j).sum()) for j in range(3)] == [1384, 1598, 2358]
    assert len(np.unique(protein * 3 + label)) == 436
    assert sha(files['review']) == PINS['review']
    with files['review'].open('r', encoding='utf8', newline='') as fp:
        y = np.array([float(r['Label']) for r in csv.DictReader(fp)])
    assert set(np.unique(y)) == {0, 1} and len(y) == N and y.sum() == 2578
    summary = {r['method']: r for r in content(files['summary'])}
    detail = {(r['method'], r['stratum']): r for r in content(files['subgroups']) if r['axis'] == 'affinity'}
    return scores, flags, ref, y, drug, protein, label, summary, detail


def draws(keys, rng, n):
    uniq, idx = np.unique(keys, return_inverse=True)
    size = len(uniq)
    atoms = rng.integers(size, size=(n, size)) + size * np.arange(n)[:, None]
    return np.bincount(atoms.ravel(), minlength=n * size).reshape(n, size)[:, idx.ravel()].astype(float)


def prepare(s, mask):
    ix = np.flatnonzero(mask)
    ix = ix[np.argsort(-s[ix], kind='stable')]
    cuts = np.r_[0, np.flatnonzero(np.diff(s[ix])) + 1]
    labels = np.cumsum(np.isin(np.arange(len(ix)), cuts)) - 1
    return ix, cuts, labels


def issued(weight, spec, k):
    ids, cuts, labels = spec
    counts = np.add.reduceat(weight[:, ids], cuts, axis=1)
    above = counts.cumsum(1) - counts
    ratio = np.clip((k - above) / np.maximum(counts, 1.0), 0, 1)
    chosen = ratio[:, labels] * weight[:, ids]
    np.testing.assert_allclose(chosen.sum(1), np.broadcast_to(k, (len(weight), 1))[:, 0], atol=1e-8)
    return ids, chosen


def assess(weight, values, spec, flags, y, group, targets):
    all_weight = weight.sum(1)
    assert np.all(all_weight > 0)
    global_ix, global_choice = issued(weight, values, (BUDGET / N) * all_weight[:, None])
    global_choice *= N / all_weight[:, None]
    global_group = group[global_ix]
    rows = []
    for j, (ids, cuts, labels) in enumerate(spec):
        w = weight[:, ids]
        n = len(ids)
        raw = np.add.reduceat(w, cuts, axis=1)
        plus = np.add.reduceat(w * y[ids], cuts, axis=1)
        mass = raw.sum(1)
        pos = plus.sum(1)
        neg = mass - pos
        assert np.all(pos > 0) and np.all(neg > 0)
        cum = plus.cumsum(1)
        size = raw.cumsum(1)
        auc = np.sum((raw - plus) * (cum - 0.5 * plus), axis=1) / (pos * neg)
        ap = np.sum(plus * cum / np.maximum(size, 1.0), axis=1) / pos
        threshold = w @ flags[ids]
        recovered = w @ (y[ids] * flags[ids])
        outside = global_group == j
        calls = global_choice @ outside
        reports = global_choice @ (outside * y[global_ix])
        fixed = []
        for k in targets[j]:
            take = (k / n) * mass
            retain = np.clip(take[:, None] - (size - raw), 0, raw)
            fixed.append((retain * plus / np.maximum(raw, 1.0)).sum(1) * n / mass)
        rows.append(
            np.column_stack(
                (auc, ap, threshold * n / mass, recovered * n / mass, recovered / pos, calls, reports, *fixed)
            )
        )
    out = np.stack(rows, axis=1)
    np.testing.assert_allclose(out[:, :, 5].sum(1), BUDGET, atol=1e-8)
    return out


def table(path, values):
    with path.open('w', encoding='utf8', newline='') as fp:
        w = csv.DictWriter(fp, fieldnames=list(values[0]), lineterminator='\n', delimiter='\t')
        w.writeheader()
        for row in values:
            w.writerow({k: format(v, '.12f') if isinstance(v, (np.float64, float)) else v for k, v in row.items()})


def run(graph, strata, core, review, dst, reps):
    assert __debug__ and reps in (64, 4096) and not dst.exists()
    scores, flags, ref, y, drug, protein, labels, summary, detail = inputs(graph, strata, core, review)
    counts = np.bincount(labels)
    ideal = counts * (BUDGET / N)
    quotas = np.floor(ideal).astype(int)
    quotas[np.argsort(-(ideal - quotas))[: BUDGET - quotas.sum()]] += 1
    assert quotas.tolist() == [422, 488, 719]
    global_spec = [prepare(s, np.ones(N, bool)) for s in scores.T]
    specs = [[prepare(s, labels == j) for j in range(3)] for s in scores.T]
    targets = [(quotas[j], int(flags[labels == j, 0].sum()), int(flags[labels == j, 2].sum())) for j in range(3)]
    assert all(sum(v[k] for v in targets) == int(flags[:, idx].sum()) for k, idx in [(1, 0), (2, 2)])

    opportunities = np.array([[ref[i, labels == j].sum() for j in range(3)] for i in range(4)])
    np.testing.assert_allclose(opportunities.sum(1), BUDGET)
    np.testing.assert_allclose(opportunities[0], [row[1] for row in targets])
    targets = [(*old, *opportunities[:, j]) for j, old in enumerate(targets)]

    def evaluate(w):
        return np.stack(
            [assess(w, a, b, f, y, labels, targets) for a, b, f in zip(global_spec, specs, flags.T, strict=True)],
            axis=1,
        )

    original = evaluate(np.ones((1, N)))[0]
    records = []
    for i, name in enumerate(METHODS):
        np.testing.assert_allclose(original[i, :, 6].sum(), float(summary[name]['reports_1629']))
        _, actual = issued(np.ones((1, N)), global_spec[i], BUDGET)
        np.testing.assert_allclose(actual[0], ref[i, global_spec[i][0]], atol=1e-8)
        for j, interval in enumerate(GROUP):
            row = detail[name, interval]
            np.testing.assert_allclose(
                original[i, j, :5], [float(row[k]) for k in ['auc', 'ap', 'calls', 'reports', 'recall']], atol=1e-10
            )
            info = dict(
                method=name,
                similarity=interval,
                pairs=counts[j],
                proteins=row['receptors'],
                connectivities=row['connectivity'],
                reports=row['positive'],
                quota=targets[j][0],
                reference_budget=targets[j][1],
                graph_budget=targets[j][2],
            )
            for v, num in zip(
                ('proteins', 'connectivities', 'reports'),
                [len(np.unique(protein[labels == j])), len(np.unique(drug[labels == j])), y[labels == j].sum()],
                strict=True,
            ):
                assert int(info[v]) == num
            if i in (0, 2):
                np.testing.assert_allclose(original[i, j, 8 + (i == 2)], original[i, j, 3])
            np.testing.assert_allclose(original[i, j, 10 + i], original[i, j, 6])
            np.testing.assert_allclose(original[i, j, 10], original[i, j, 8])
            records.append(dict(**info, **dict(zip(ALL_METRICS, original[i, j], strict=True))))
    rng = np.random.default_rng(SEED)
    all_boot = []
    for count in range(0, reps, BATCH):
        w = draws(drug, rng, BATCH) * draws(protein, rng, BATCH)
        all_boot.append(evaluate(w))
        if (count + BATCH) % 1024 == 0:
            print(count + BATCH, 'draws', flush=True)
    boots = np.concatenate(all_boot)

    def components(arr):
        # Compare each ordering under both original allocations before averaging.
        values = []
        for i in range(1, len(METHODS)):
            a = arr[:, 0, :, 10]
            b = arr[:, i, :, 10]
            c = arr[:, 0, :, 10 + i]
            d = arr[:, i, :, 10 + i]
            order = 0.5 * ((b - a) + (d - c))
            change = 0.5 * ((c - a) + (d - b))
            np.testing.assert_allclose(order + change, d - a, atol=1e-8)
            v = np.stack([order, change, d - a], axis=-1)
            values.append(np.concatenate([v, v.sum(axis=1, keepdims=True)], axis=1))
        return np.stack(values, axis=1)

    position = components(original[None])[0]
    repeats = components(boots)
    np.testing.assert_allclose(position[:, :3, 2], original[1:, :, 6] - original[:1, :, 6], atol=1e-8)
    delta = original[1:, :, :10] - original[:1, :, :10]
    samples = boots[:, 1:, :, :10] - boots[:, :1, :, :10]
    std = samples.std(0, ddof=1)
    assert np.isfinite(std).all() and std.min() > 0
    lower, upper = np.quantile(samples, [0.025, 0.975], axis=0)
    spread = repeats.std(0, ddof=1)
    assert spread.min() > 0 and np.isfinite(spread).all()
    family = std.size + spread.size
    assert family == 126
    change = np.max(np.abs((samples - delta) / std), axis=(1, 2, 3))
    shares = np.max(np.abs((repeats - position) / spread), axis=(1, 2, 3))
    critical = np.quantile(np.maximum(change, shares), 0.95)
    accounting = []
    for i, name in enumerate(METHODS[1:]):
        for j, stratum in enumerate((*GROUP, 'all')):
            for k, kind in enumerate(('within_order', 'opportunity', 'total')):
                value = position[i, j, k]
                low, hi = np.quantile(repeats[:, i, j, k], [0.025, 0.975])
                se = spread[i, j, k]
                accounting.append(
                    dict(
                        method=name,
                        similarity=stratum,
                        term=kind,
                        change=value,
                        lo=low,
                        hi=hi,
                        se=se,
                        draws=reps,
                        comparisons=family,
                        critical=critical,
                        simultaneous_lo=value - critical * se,
                        simultaneous_hi=value + critical * se,
                    )
                )

    effects = []
    for ix, name in enumerate(METHODS[1:]):
        for j, interval in enumerate(GROUP):
            for k, key in enumerate(MEASURES):
                h = ix, j, k
                value = delta[h]
                effects.append(
                    dict(
                        method=name,
                        reference='Komet',
                        similarity=interval,
                        metric=key,
                        observed=original[ix + 1, j, k],
                        reference_value=original[0, j, k],
                        difference=value,
                        lo=lower[h],
                        hi=upper[h],
                        se=std[h],
                        draws=reps,
                        comparisons=family,
                        critical=critical,
                        simultaneous_lo=value - critical * std[h],
                        simultaneous_hi=value + critical * std[h],
                    )
                )
    dst.mkdir(parents=True)
    out = {}
    for key, rows in [('scores', records), ('effects', effects), ('accounting', accounting)]:
        p = dst / (key + '.tsv')
        table(p, rows)
        out[p.name] = {'rows': len(rows), 'sha256': sha(p)}
    proof = dict(
        inputs=PINS,
        files=out,
        draws=reps,
        seed=SEED,
        development_only=True,
        exploratory=True,
        source=sha(Path(__file__)),
    )
    (dst / 'receipt.json').write_bytes((json.dumps(proof, sort_keys=True, indent=2) + '\n').encode())
    print(
        'Verified', len(records), 'aggregates', len(effects) + len(accounting), 'contrasts', sha(dst / 'receipt.json')
    )


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['graph', 'strata', 'core', 'review', 'dst']:
        p.add_argument(name, type=Path)
    p.add_argument('--reps', type=int, default=4096, choices=[64, 4096])
    run(**vars(p.parse_args()))
