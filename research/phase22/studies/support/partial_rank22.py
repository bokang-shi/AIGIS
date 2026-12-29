"""Average ROC recovery over low sampled-pair selection rates with exact tie interpolation."""

from pathlib import Path
from importlib import import_module
import argparse

import numpy as np
from scipy.integrate import trapezoid
from sklearn.metrics import roc_curve
import review_rank22 as R
from f5_review import rank

L, S, V, N = R.L, R.shared.S, R.shared.V, R.shared.N
BUDGETS = {'one_pct': 0.01, 'two_and_half_pct': 0.025, 'Komet_89': 89 / 2762, 'five_pct': 0.05, 'ten_pct': 0.10}
LIMIT = np.array(list(BUDGETS.values()))
COLUMNS = ('mean_recall', 'endpoint_recall', 'nominal_reports')
SEED = 172021


def area(engine, weights, truth):
    # Compute the integral in sampled-count units. An empirical tie contributes
    # a straight segment. At an exact endpoint include all zero-width gains.
    ids, stop = engine
    v = weights[:, ids]
    reports = np.cumsum(v * truth[ids], axis=1)[:, stop]
    sampled = np.cumsum(v * (1 - truth[ids]), axis=1)[:, stop]
    assert np.min(reports[:, -1]) > 0 and np.min(sampled[:, -1]) > 0
    recall = reports / reports[:, -1:]
    width = np.diff(sampled, axis=1, prepend=0.0)
    left = np.concatenate([np.zeros((len(v), 1)), recall[:, :-1]], axis=1)
    accumulated = np.cumsum(width * (left + recall) * 0.5, axis=1)
    count = sampled[:, -1:] * LIMIT[None, :]
    # Protect exact integer boundaries against division and multiplication
    # roundoff. Quantities here are empirical multiplicities, not arbitrary scores.
    count = np.where(np.abs(count - np.rint(count)) < 1.0e-10, np.rint(count), count)
    upper = np.array([np.searchsorted(row, cut, side='right') for row, cut in zip(sampled, count)])
    batch = np.arange(len(v))[:, None]
    edge = sampled[batch, upper]
    start = np.where(upper > 0, sampled[batch, upper - 1], 0.0)
    s = left[batch, upper]
    t = recall[batch, upper]
    assert (edge > start).all() and (edge > count).all() and (start <= count).all()
    fraction = (count - start) / (edge - start)
    r = s + fraction * (t - s)
    prev = np.where(upper > 0, accumulated[batch, upper - 1], 0.0)
    avg = (prev + (count - start) * (s + r) * 0.5) / count
    assert np.min(avg) >= 0 and np.max(avg) < 1.0000001 and np.min(r - avg) > -1.0e-8
    return np.stack((avg, r, r * 2578), axis=-1)


def external(scores, weights, truth):
    f, t, _ = roc_curve(truth, scores, sample_weight=weights, drop_intermediate=False)
    computed = []
    for cutoff in LIMIT:
        take = f <= cutoff
        y = np.interp(cutoff, f, t)
        computed.append([trapezoid(np.r_[t[take], y], np.r_[f[take], cutoff]) / cutoff, y])
    return np.asarray(computed)


def check():
    y = np.array([1.0, 0.0, 1.0, 0.0, 1.0, 1.0])
    x = np.array([4.0, 3.0, 3.0, 3.0, 2.0, 1.0])
    mass = np.array([[1.0, 2.0, 2.0, 1.0, 1.0, 1.0], [0.0, 3.0, 1.0, 1.0, 2.0, 0.0], [2.0, 0.0, 0.0, 1.0, 2.0, 0.0]])
    rates = area(rank(x), mass, y)
    for j, row in enumerate(mass):
        np.testing.assert_allclose(rates[j, :, :2], external(x, row, y), rtol=0, atol=1.0e-11)
    np.testing.assert_allclose(
        area(rank(np.zeros(len(y))), np.ones((1, len(y))), y)[0, :, 0], LIMIT / 2, atol=1.0e-14, rtol=0
    )


def paired(card, arrays, y, d, t, pairs, draws=S.B):
    assert len(y) == N and y.sum() == 2578
    names = card['methods']
    active = list(dict.fromkeys(m for pair in pairs for m in pair))
    a = {m: rank(arrays['scores'][V:, names.index(m)]) for m in names}
    point = {m: area(z, np.ones((1, N)), y)[0] for m, z in a.items()}
    for m in names:
        x = arrays['scores'][V:, names.index(m)]
        np.testing.assert_allclose(point[m][:, :2], external(x, np.ones(N), y), atol=1e-10, rtol=0.0)
    raw = []
    for name in names:
        for k, (label, f) in enumerate(BUDGETS.items()):
            base = dict(method=name, role=R.title(name), limit=label, fraction=f, sampled=f * 2762)
            raw.append(dict(base, **dict(zip(COLUMNS, point[name][k], strict=True))))
    boot = {m: [] for m in active}
    rng = np.random.default_rng(SEED)
    for j in range(0, draws, S.BLOCK):
        w = S.product(d, t, rng)[: draws - j]
        for m in active:
            boot[m].append(area(a[m], w, y))
    sample = {m: np.concatenate(v) for m, v in boot.items()}
    rows = []
    for left, right in pairs:
        delta = sample[left] - sample[right]
        ci = np.quantile(delta, [0.025, 0.5, 0.975], axis=0)
        for idx, (label, f) in enumerate(BUDGETS.items()):
            for col, key in enumerate(COLUMNS):
                v, z = point[left][idx, col], point[right][idx, col]
                lo, med, hi = ci[:, idx, col]
                rows.append(
                    dict(
                        method=left,
                        reference=right,
                        limit=label,
                        fraction=f,
                        metric=key,
                        observed=v,
                        baseline=z,
                        difference=v - z,
                        low=lo,
                        median=med,
                        high=hi,
                        draws=draws,
                    )
                )
    return raw, rows


def main(pin):
    check()
    card, arrays = L.restore(pin)
    engine = import_module('f5_review')
    y, d, t = engine.reviewed()
    folder = L.r.REPORT / 'partial'
    assert not folder.exists()
    point, paired_rows = paired(card, arrays, y, d, t, R.PAIRS)
    folder.mkdir()
    files = {}
    for key, rows in [('partial_roc', point), ('partial_pairs', paired_rows)]:
        path = folder / (key + '.tsv')
        L.D.save_rows(path, rows)
        files[path.name] = dict(rows=len(rows), sha256=L.cfg.sha(path))
    L.D.save_json(
        folder / 'manifest.json',
        dict(
            seal=pin,
            source=L.cfg.sha(Path(__file__)),
            files=files,
            draws=S.B,
            seed=SEED,
            task='F5_reviewed_held_receptor_early_recovery',
            development_only=True,
            review_source=L.D.PINNED['review']['test.csv']['sha256'],
        ),
    )
    for row in point:
        if row['limit'] == 'five_pct' and row['method'] in R.KEYS + ('Komet', 'A_support'):
            print(row['method'], *[round(row[k], 6) for k in COLUMNS])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seal', required=True)
    with L.threadpool_limits(1):
        main(parser.parse_args().seal)
