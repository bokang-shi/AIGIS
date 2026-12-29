"""Assess the pre-issued opinion pools and correction controls on the pinned F5 review only."""

from importlib import import_module
import argparse

import numpy as np
import fuse_issue22 as L

T, V, N = L.T, L.V, L.N
a, c, D, S = L.a, L.c, L.D, L.S
FRAC = np.asarray(L.COSTS) / N
ORIGINAL = (
    'Komet',
    'Komet_fresh',
    'B_komet_mean',
    'B_komet_full',
    'B_both_full',
    'B_self',
    'B_replica',
    'B_dual',
    'B_support',
    'B_rotated',
    'B_pool',
    'B_prefer',
    'B_reverse',
)


def measures(scores, labels):
    calls = int(scores.sum())
    tp = int(scores @ labels)
    return dict(
        calls=calls,
        recovered=tp,
        unreported=calls - tp,
        precision=tp / calls if calls else None,
        recall=tp / labels.sum(),
    )


def assessment(card, arr, y, d, t, engine, pairs=None):
    X = arr['scores'][V:]
    names = card['names']
    metrics, errors, sizes, flags = engine.get_stats(X, arr['cut'], y, d, t)
    assert sizes['protein_macro'][0] == 422 and sizes['drug_macro'][0] == 770
    np.testing.assert_array_equal(flags, arr['flags'][:, V:].T)
    rows = []
    for j, k in enumerate(names):
        selected = flags[:, j].astype('d')
        point = measures(selected, y)
        assert point['precision'] == metrics['precision'][j] and point['recall'] == metrics['recall'][j]
        row = dict(
            method=k,
            method_class=card['identity'][k],
            records=N,
            reports=int(y.sum()),
            validation_cutoff=arr['cut'][j],
            calls=point['calls'],
            tp=point['recovered'],
            fp=point['unreported'],
            **{name: values[j] for name, values in metrics.items()},
        )
        for i, cost in enumerate(L.COSTS):
            hit = arr['weights'][j, i] @ y
            row['reports_' + str(cost)] = hit
            row['precision_' + str(cost)] = hit / cost
            row['recall_' + str(cost)] = hit / y.sum()
        rows.append(row)
    effects = []
    for left, right in pairs or L.comparison():
        i, j = names.index(left), names.index(right)
        for key, values in metrics.items():
            half = 1.96 * np.linalg.norm(errors[key][:, i] - errors[key][:, j])
            change = values[i] - values[j]
            n, p = sizes[key]
            effects.append(
                dict(
                    method=left,
                    reference=right,
                    metric=key,
                    records=N,
                    mixed=n,
                    comparisons=p,
                    observed=values[i],
                    baseline=values[j],
                    difference=change,
                    low=change - half,
                    high=change + half,
                )
            )
    return dict(summary=rows, paired=effects)


def confidence(card, arr, y, val):
    rows = []
    abstain = []
    for j, k in enumerate(card['names']):
        cutoff = arr['cut'][j]
        prediction = arr['flags'][j, V:]
        for i, pct in enumerate(L.COVERAGE):
            target = arr['threshold'][j, i]
            level = arr['level'][j, i]
            vc, ac = arr['calls'][j, i, :V], arr['calls'][j, i, V:]
            vk, ak = arr['retained'][j, i, :V], arr['retained'][j, i, V:]
            assert (np.mean(vc) >= pct / 100 - 0.5 / V) and (np.mean(vk) >= pct / 100 - 0.5 / V)
            np.testing.assert_array_equal(ac, arr['scores'][V:, j] >= target)
            rows.append(
                dict(
                    method=k,
                    target_percent=pct,
                    threshold=target,
                    validation_coverage=np.mean(vc),
                    validation_precision=(vc @ val) / vc.sum(),
                    records=N,
                    reports=int(y.sum()),
                    coverage=np.mean(ac),
                    **measures(ac, y),
                )
            )
            accepted = prediction & ak
            results = measures(accepted, y)
            hit = results['recovered']
            miss = int(np.sum(ak & ~prediction & (y > 0)))
            assert hit + miss == int(ak @ y)
            abstain.append(
                dict(
                    method=k,
                    target_percent=pct,
                    cutoff=cutoff,
                    minimum_distance=level,
                    validation_coverage=np.mean(vk),
                    records=N,
                    retained=int(ak.sum()),
                    withheld=N - int(ak.sum()),
                    coverage=ak.mean(),
                    retained_reports=hit + miss,
                    missed_retained=miss,
                    conditional_error=(miss + results['unreported']) / ak.sum() if ak.any() else None,
                    **results,
                )
            )
    return dict(positive_coverage=rows, selective_coverage=abstain)


def repeat(card, arr, y, engine):
    rows = []
    for j, k in enumerate(card['cells']):
        for trial, x in enumerate(arr['blocks'][j]):
            cutoff = arr['cell_cut'][j, trial]
            z = x[V:]
            called = (z >= cutoff).astype('d')
            profile = engine.classifier_rates(called[:, None], y)
            opportunity = engine.allocation(engine.rank(z), np.ones((1, N)), y, FRAC)[0]
            rows.append(
                dict(
                    method=k,
                    sample_partition=trial // 3 + 1,
                    booster_group=trial % 3 + 1,
                    validation_cutoff=cutoff,
                    **{name: value[0] for name, value in profile.items()},
                    **{'reports_' + str(v): opportunity[i, 2] for i, v in enumerate(L.COSTS)},
                )
            )
    return dict(cells=rows)


def product(card, arr, y, engine, draws=S.B, pairs=None):
    # Resample whole receptor and molecular groups. Shared identifiers have shared
    # weights between validation and assessment in the reestimated-cutoff arm.
    pairs = pairs or L.comparison()
    methods = list(dict.fromkeys(k for pair in pairs for k in pair))
    bank = {}
    for k in methods:
        i = card['names'].index(k)
        x = arr['scores'][:, i]
        bank[k] = (S.Order(x[:V]), x[V:], arr['flags'][i, V:], engine.rank(x[V:]))
    _, t, d, _ = D.packet()
    validation = D.validation()

    def run(w):
        outputs = {}
        v, ap = w[:, :V], w[:, V:]
        for k, (order, x, locked, rank) in bank.items():
            fixed = S.stats(ap, y, locked[None, :])[:, :3]
            renewed = S.stats(ap, y, x[None, :] >= order.cutoff(v, validation)[:, None])[:, :3]
            budgets = engine.allocation(rank, ap, y, FRAC)
            outputs[k] = np.concatenate((fixed[:, None, :], renewed[:, None, :], budgets), 1)
        return outputs

    initial = run(np.ones((1, V + N)))
    for name in methods:
        np.testing.assert_allclose(initial[name][:, 0], initial[name][:, 1])
        j = card['names'].index(name)
        np.testing.assert_allclose(initial[name][0, 2:, 2], arr['weights'][j] @ y, atol=1e-8)
    rng = np.random.default_rng(S.SEED)
    assert draws % S.BLOCK == 0
    sample = {k: [] for k in methods}
    for offset in range(0, draws, S.BLOCK):
        values = run(S.product(d[T:], t[T:], rng))
        for k in methods:
            sample[k].append(values[k])
        if (offset + S.BLOCK) % 512 == 0:
            print('Paired', offset + S.BLOCK, flush=True)
    samples = {k: np.concatenate(v, 0) for k, v in sample.items()}
    results = []
    for left, right in pairs:
        delta = samples[left] - samples[right]
        lo, mid, hi = np.quantile(delta, [0.025, 0.5, 0.975], axis=0)
        for j, how in enumerate(('fixed_MCC', 'reestimated_MCC', *('fixed_' + str(c) for c in L.COSTS))):
            for i, stat in enumerate(('precision', 'recall', 'reports')):
                a = initial[left][0, j, i]
                b = initial[right][0, j, i]
                results.append(
                    dict(
                        method=left,
                        reference=right,
                        policy=how,
                        metric=stat,
                        draws=draws,
                        observed=a,
                        baseline=b,
                        difference=a - b,
                        low=lo[j, i],
                        median=mid[j, i],
                        high=hi[j, i],
                        fraction_positive=(delta[:, j, i] > 0).mean(),
                    )
                )
    return dict(crossed=results)


def main(pin, action):
    card, arr = L.check(pin)
    engine = import_module('f5_review')
    y, d, t = engine.reviewed()
    assert len(y) == N and y.sum() == 2578 and len(np.unique(d)) == 2882 and len(np.unique(t)) == 436
    folder = L.t.ROOT / action
    assert not folder.exists()
    if action == 'public':
        tables = assessment(card, arr, y, d, t, engine)
        tables.update(confidence(card, arr, y, D.validation()))
        tables.update(repeat(card, arr, y, engine))
        for row in tables['summary']:
            if row['method'] in ORIGINAL:
                print(
                    row['method'],
                    row['calls'],
                    row['tp'],
                    *[round(row[k], 6) for k in ('precision', 'recall', 'auc', 'ap', 'reports_1629')],
                )
    else:
        tables = product(card, arr, y, engine)
    folder.mkdir()
    records = {}
    for name, values in tables.items():
        location = folder / (name + '.tsv')
        D.save_rows(location, values)
        records[location.name] = dict(rows=len(values), sha256=c.digest(location))
    manifest = dict(
        source=c.digest(c.HERE / 'fuse_read22.py'),
        seal=pin,
        files=records,
        development_only=True,
        review=D.PINNED['review']['test.csv']['sha256'],
        assignments=240,
        primary=card['primary'],
        draws=S.B if action == 'intervals' else 0,
    )
    D.save_json(folder / 'manifest.json', manifest)
    print('Verified', len(records), c.digest(folder / 'manifest.json'))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['public', 'intervals'])
    p.add_argument('--seal', required=True)
    args = p.parse_args()
    with a.train.threadpool_limits(1):
        main(args.seal, args.action)
