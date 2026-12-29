"""Attribute paired F5 changes to sample ordering and call volume, preserving historical thresholds."""

import argparse
import os
from importlib import import_module
from pathlib import Path
import numpy as np
from scipy.stats import rankdata

import controls_km22 as study
import decision_uncertainty22 as S

D, c = study.D, study.c
TR, V, N = study.TR, study.V, study.N
SEED = 719213
METRICS = ('precision', 'recall', 'reports', 'nonreports', 'calls')
CONTRIBUTIONS = ('total', 'ordering', 'volume', 'at_left_count', 'at_right_count')
PROFILES = ('fixed_MCC', 'reestimated_MCC')
HISTORICAL = [
    ('B_both_full', 'A_both_full'),
    ('B_both_half', 'A_both_half'),
    ('B_both_full', 'Komet'),
    ('B_both_half', 'Komet'),
    ('A_both_full', 'Komet'),
    ('B_both_full', 'H_B_cautious'),
    ('B_both_full', 'B_both_half'),
    ('B_both_half', 'B_r0s0_half'),
]
EXTENDED = [
    ('B_both_full', 'B_komet_mean'),
    ('B_both_full', 'B_komet_full'),
    ('B_both_half', 'B_komet_half'),
    ('A_both_full', 'A_komet_mean'),
    ('A_both_full', 'A_komet_full'),
    ('B_komet_mean', 'A_komet_mean'),
    ('B_komet_full', 'A_komet_full'),
    ('B_ranking_full', 'B_komet_full'),
    ('B_specific_full', 'B_komet_full'),
]


def prefix_counts(count, hit, want, total, positive):
    assert np.all(want > 0) and np.all(want <= count[:, -1]) and np.all(positive > 0)
    j = np.fromiter((np.searchsorted(x, k) for x, k in zip(count, want, strict=True)), dtype='i4')
    i = np.arange(len(j))
    n0 = np.where(j > 0, count[i, j - 1], 0)
    h0 = np.where(j > 0, hit[i, j - 1], 0)
    increments = count[i, j] - n0
    assert np.all(increments > 0)
    share = (want - n0) / increments
    assert np.all(share > 0) and np.all(share <= 1)
    tp = h0 + share * (hit[i, j] - h0)
    return np.column_stack([tp / want, tp / positive, N * tp / total, N * (want - tp) / total, N * want / total])


def exact(ll, rr, lr, rl):
    # Index one designates the forecast and index two its call budget.
    total = ll - rr
    ordering = 0.5 * ((ll - rl) + (lr - rr))
    volume = 0.5 * ((ll - lr) + (rl - rr))
    np.testing.assert_allclose(total, ordering + volume, atol=1.0e-10, rtol=1.0e-12)
    np.testing.assert_allclose(ordering[:, -1], 0.0, atol=1.0e-10)
    return np.stack([total, ordering, volume, ll - rl, lr - rr], axis=1)


def setup(card, values, pairs):
    registry = {}
    for name in dict.fromkeys(k for pair in pairs for k in pair):
        j = card['methods'].index(name)
        x = values['scores'][:, j]
        current = values['decisions'][:, 0, j]
        threshold = card['policies']['validation_cutoffs'][name]
        np.testing.assert_array_equal(current, x[V:] >= threshold)
        registry[name] = dict(val=S.Order(x[:V]), app=S.Order(x[V:]), fixed=current)
    return registry


def effect(registry, pairs, weight, yv, y):
    a, b = weight[:, :V], weight[:, V:]
    total = b.sum(1)
    positive = b @ y
    at = {}
    budgets = {}
    for name, owner in registry.items():
        cut = owner['val'].cutoff(a, yv)
        app = owner['app']
        own = np.stack([b @ owner['fixed'], np.sum(b * (app.s[None, :] >= cut[:, None]), axis=1)])
        budgets[name] = own
        at[name] = (app.cumulative(b), app.cumulative(b * y[None, :]))

    def use(source, budget, j):
        return prefix_counts(*at[source], budgets[budget][j], total, positive)

    return {
        pair: np.stack([exact(use(l, l, j), use(r, r, j), use(l, r, j), use(r, l, j)) for j in range(2)], axis=1)
        for pair in pairs
        for l, r in [pair]
    }


def assess(card, arrays, pairs, vy, y, draws):
    method = setup(card, arrays, pairs)
    observed = effect(method, pairs, np.ones((1, N + V)), vy, y)
    _, t, g, _ = D.packet()
    rng = np.random.default_rng(S.SEED)
    backup = {pair: [] for pair in pairs}
    for first in range(0, draws, S.BLOCK):
        w = S.product(g[TR:], t[TR:], rng)
        rows = effect(method, pairs, w, vy, y)
        for key, values in rows.items():
            backup[key].append(values)
        if (first + S.BLOCK) % 512 == 0:
            print('resampled', first + S.BLOCK, flush=True)
    records = []
    for l, r in pairs:
        point = observed[(l, r)][0]
        np.testing.assert_allclose(point[0], point[1], atol=1.0e-10)
        samples = np.concatenate(backup[(l, r)], axis=0)
        assert len(samples) == draws
        bounds = np.quantile(samples, [0.025, 0.5, 0.975], axis=0)
        for j, state in enumerate(PROFILES):
            for k, part in enumerate(CONTRIBUTIONS):
                for u, metric in enumerate(METRICS):
                    lo, mid, hi = bounds[:, j, k, u]
                    records.append(
                        dict(
                            method=l,
                            reference=r,
                            policy=state,
                            component=part,
                            metric=metric,
                            draws=draws,
                            difference=point[j, k, u],
                            low=lo,
                            median=mid,
                            high=hi,
                            fraction_positive=float((samples[:, j, k, u] > 0).mean()),
                        )
                    )
    return records


def plateau(card, arrays, pairs, validation, y):
    rows = []
    registry = setup(card, arrays, pairs)
    for name, study0 in registry.items():
        item = study0['val']
        n = len(validation)
        pos = validation.sum()
        count = item.end + 1.0
        tp = validation[item.i].cumsum()[item.end]
        mcc = (tp * n - pos * count) / np.sqrt((count * (n - count) * pos * (n - pos)).clip(1.0))
        chosen = int(mcc.argmax())
        assert item.threshold[chosen] == card['policies']['validation_cutoffs'][name]
        for tol in (0.0, 0.001, 0.005):
            possible = item.threshold[mcc.max() - mcc <= tol + 1.0e-14]
            flags = study0['app'].s[None, :] >= possible[:, None]
            p = flags.sum(1)
            hits = flags @ y
            assert np.all(p > 0)
            rows.append(
                dict(
                    method=name,
                    tolerance=tol,
                    blocks=len(possible),
                    distinct=len(np.unique(p)),
                    original_cutoff=item.threshold[chosen],
                    mcc=mcc[chosen],
                    low_cutoff=possible.min(),
                    high_cutoff=possible.max(),
                    minimum_calls=p.min(),
                    maximum_calls=p.max(),
                    minimum_precision=(hits / p).min(),
                    maximum_precision=(hits / p).max(),
                    minimum_recall=hits.min() / y.sum(),
                    maximum_recall=hits.max() / y.sum(),
                )
            )
    return rows


def concordance(x, y):
    gains = x[y > 0, None] - x[None, y == 0]
    assert gains.size
    return float(np.mean((gains > 0) + 0.5 * (gains == 0)))


def receptor(card, values, y, matched):
    x = study.h.load()
    t = x['t'][-N:]
    B = x['B_signals'][-N:, 3].max(1)
    A = x['A_signals'][-N:, 3].max(1)
    groups = [('B_both_full', 'A_both_full'), ('B_both_half', 'A_both_half')]
    if matched:
        groups.extend([('B_komet_mean', 'A_komet_mean'), ('B_komet_full', 'A_komet_full')])
    rng = np.random.default_rng(SEED)
    output = []
    for left, right in groups:
        lv, rv = [values['scores'][V:, card['methods'].index(k)] for k in (left, right)]
        lrank, rrank = [(rankdata(z, method='average') - 0.5) / len(z) for z in (lv, rv)]
        records = []
        for unit in np.unique(t):
            choose = t == unit
            delta = B[choose] - A[choose]
            assert np.ptp(delta) == 0
            label = 1 if delta[0] >= 0.05 else (-1 if delta[0] <= -0.05 else 0)
            truth = y[choose]
            if truth.max() == truth.min():
                continue
            gap = lrank[choose] - rrank[choose]
            records.append(
                [
                    label,
                    delta[0],
                    concordance(lv[choose], truth),
                    concordance(rv[choose], truth),
                    np.mean(gap[truth > 0]),
                    np.mean(gap[truth == 0]),
                    len(truth),
                    truth.sum(),
                ]
            )
        a = np.array(records)
        assert len(a) == 422
        for subset, value in [('B_closer', 1), ('A_closer', -1), ('similar', 0), ('all', None)]:
            b = a if value is None else a[a[:, 0] == value]
            assert len(b) > 2
            samples = rng.integers(0, len(b), size=(S.B, len(b)))
            metrics = dict(
                within_protein=b[:, 2] - b[:, 3],
                report_percentile=b[:, 4],
                sampled_percentile=b[:, 5],
                relative_separation=b[:, 4] - b[:, 5],
            )
            for key, k in metrics.items():
                lo, mid, hi = np.quantile(k[samples].mean(1), [0.025, 0.5, 0.975])
                output.append(
                    dict(
                        method=left,
                        reference=right,
                        stratum=subset,
                        metric=key,
                        draws=S.B,
                        mixed_proteins=len(b),
                        pairs=int(b[:, 6].sum()),
                        reports=int(b[:, 7].sum()),
                        affinity_difference=b[:, 1].mean(),
                        left_ordering=b[:, 2].mean(),
                        right_ordering=b[:, 3].mean(),
                        difference=k.mean(),
                        low=lo,
                        median=mid,
                        high=hi,
                    )
                )
    return output


def run(pin, matched):
    pairs = EXTENDED if matched else HISTORICAL
    if matched:
        import locks_km22 as receipt
    else:
        receipt = study.old
    card, values = receipt.restore(pin)
    folder = study.ROOT / ('bankMatched' if matched else 'bankHistorical')
    assert not folder.exists()
    engine = import_module('f5_review')
    y, d, t = engine.reviewed()
    vy = D.validation()
    tables = dict(plateau=plateau(card, values, pairs, vy, y), receptor=receptor(card, values, y, matched))
    tables['effects'] = assess(card, values, pairs, vy, y, S.B)
    folder.mkdir(exist_ok=False)
    out = {}
    for name, rows in tables.items():
        path = folder / (name + '.tsv')
        D.save_rows(path, rows)
        out[path.name] = dict(sha256=c.digest(path), rows=len(rows))
    D.save_json(
        folder / 'manifest.json',
        dict(
            files=out,
            seal=pin,
            protocol=c.digest(c.HERE / 'BANKS.md'),
            script=c.digest(Path(__file__)),
            matched=matched,
            draws=S.B,
            product=S.SEED,
            protein_seed=SEED,
            development_only=True,
        ),
    )
    for r in tables['effects']:
        if r['policy'] == 'fixed_MCC' and r['metric'] == 'precision' and r['component'] in ('ordering', 'volume'):
            print(r['method'], r['reference'], r['component'], *[round(r[k], 6) for k in ('difference', 'low', 'high')])
    print('Recovered', len(out), c.digest(folder / 'manifest.json'))


if __name__ == '__main__':
    assert 'F5_REVIEW' in os.environ
    p = argparse.ArgumentParser()
    p.add_argument('--matched', action='store_true')
    p.add_argument('--seal', required=True)
    args = p.parse_args()
    with study.train.threadpool_limits(1):
        run(args.seal, args.matched)
