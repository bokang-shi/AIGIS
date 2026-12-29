"""Read retrospective allocations on the pinned reviewed F5 development roster."""

from importlib import import_module
import argparse
from pathlib import Path

import numpy as np

import opportunity22 as O

S, c, D, N, T, V = O.S, O.c, O.D, O.N, O.T, O.V
METRICS = ('reports', 'precision', 'recall', 'group_reports', 'group_nonreports', 'group_calls', 'other_reports')


def allocation(order, x, w, n):
    policy = order.prefix(w, n)
    return w * order.evaluate(policy, x)


class Floor:
    def __init__(self, x, masks, cost):
        self.x = x
        self.cost = cost
        self.all = S.Order(x)
        self.split = [
            (m, S.Order(x[m]), S.Order(x[~m]), O.minimum(cost, int(m.sum()), len(m), 2) / m.sum()) for m in masks
        ]

    def sample(self, w, y):
        size = w.sum(1)
        positive = w @ y
        assert size.min() > 0 and positive.min() > 0
        count = size * (self.cost / len(y))
        free = allocation(self.all, self.x, w, count)
        hits = free @ y
        mass = len(y) / size
        records = []

        def record(n, u, r):
            return np.stack(
                (r * mass, r / count, r / positive, u * mass, (n - u) * mass, n * mass, (r - u) * mass), axis=-1
            )

        for m, left, right, frac in self.split:
            base = free[:, m]
            n = base.sum(1)
            u = base @ y[m]
            before = record(n, u, hits)
            q = w[:, m].sum(1) * frac
            fix = n < q - 1e-10
            if fix.any():
                second = hits.copy()
                local = allocation(left, self.x[m], w[fix][:, m], q[fix])
                other = allocation(right, self.x[~m], w[fix][:, ~m], count[fix] - q[fix])
                u[fix] = local @ y[m]
                n[fix] = q[fix]
                second[fix] = u[fix] + other @ y[~m]
                after = record(n, u, second)
            else:
                after = before
            records.append(np.stack((before, after), axis=1))
        return np.stack(records, axis=1)


def tally(book, arr, y, t, g):
    rows = []
    results = {}
    for i, name in enumerate(book['names']):
        for j, group in enumerate(book['groups']):
            mask = arr['groups'][j]
            sim = arr['similarity'][mask]
            for k, cost in enumerate(book['budgets']):
                unconstrained = arr['weights'][i, j, k, 0]
                for h in book['halves']:
                    calls = arr['weights'][i, j, k, h]
                    ng = calls[mask].sum()
                    ok = calls @ y
                    local = calls[mask] @ y[mask]
                    moved = ((calls - unconstrained).clip(min=0)).sum()
                    lost = ((unconstrained - calls).clip(min=0)) @ y
                    added = ((calls - unconstrained).clip(min=0)) @ y
                    assert abs(ng - unconstrained[mask].sum() - moved) < 1e-9
                    assert abs(ok - unconstrained @ y - added + lost) < 1e-9
                    assert ng >= arr['floors'][j, k, h] - 1e-10
                    row = dict(
                        method=name,
                        group=group,
                        cost=cost,
                        multiplier=h / 2,
                        minimum=int(arr['floors'][j, k, h]),
                        eligible=int(mask.sum()),
                        eligible_reports=int(y[mask].sum()),
                        molecules=len(np.unique(g[mask])),
                        receptors=len(np.unique(t[mask])),
                        similarity_min=sim.min(),
                        similarity_max=sim.max(),
                        moved=moved,
                        gained_reports=added,
                        lost_reports=lost,
                        net_reports=added - lost,
                        reports=ok,
                        nonreports=cost - ok,
                        precision=ok / cost,
                        recall=ok / y.sum(),
                        group_reports=local,
                        group_nonreports=ng - local,
                        group_calls=ng,
                        group_precision=local / ng if ng else '',
                        group_recall=local / y[mask].sum() if y[mask].sum() else '',
                        other_reports=ok - local,
                        other_nonreports=cost - ng - (ok - local),
                    )
                    results[i, j, k, h] = np.array([row[key] for key in METRICS])
                    row['gain_over_same_Komet_policy'] = ok - results[0, j, k, h][0]
                    rows.append(row)
    return rows, results


def paired(book, arr, y, axis, results, draws=S.B):
    t, g = axis
    rng = np.random.default_rng(S.SEED)
    assert draws % S.BLOCK == 0
    cost = book['budgets'][0]
    arms = [Floor(x, arr['groups'], cost) for x in arr['scores']]
    measured = np.stack([o.sample(np.ones((1, N)), y)[0] for o in arms])
    for i, j, h in np.ndindex(measured.shape[:-1]):
        np.testing.assert_allclose(measured[i, j, h], results[i, j, 0, h * 2], rtol=1e-10, atol=1e-9)
    rep = []
    for _ in range(0, draws, S.BLOCK):
        w = S.product(g[T:], t[T:], rng)[:, V:]
        rep.append(np.stack([o.sample(w, y) for o in arms], axis=1))
    data = np.concatenate(rep)
    assert data.shape == (draws, *measured.shape)
    rows = []
    for i, name in enumerate(book['names']):
        for j, group in enumerate(book['groups']):
            for k, h in [(i, 0)] + ([(0, 1)] if i else []):
                paired = data[:, i, j, 1] - data[:, k, j, h]
                lo, med, hi = np.quantile(paired, [0.025, 0.50, 0.975], axis=0)
                for r, metric in enumerate(METRICS):
                    x = measured[i, j, 1, r]
                    z = measured[k, j, h, r]
                    rows.append(
                        dict(
                            method=name,
                            group=group,
                            cost=cost,
                            multiplier=1,
                            reference=book['names'][k],
                            reference_multiplier=h,
                            metric=metric,
                            observed=x,
                            baseline=z,
                            difference=x - z,
                            low=lo[r],
                            median=med[r],
                            high=hi[r],
                            draws=draws,
                        )
                    )
    return rows


def review(pin):
    card, arr = O.check(pin)
    _, t, g, _ = D.packet()
    engine = import_module('f5_review')
    y, d, seq = engine.reviewed()
    assert len(y) == N and y.sum() == 2578
    np.testing.assert_array_equal(t[-N:], seq)
    for a, b in [(g[-N:], d)]:
        np.testing.assert_array_equal(np.unique(a, return_inverse=True)[1], np.unique(b, return_inverse=True)[1])
    rows, results = tally(card, arr, y, t[-N:], g[-N:])
    contrasts = paired(card, arr, y, (t, g), results)
    dst = O.ROOT / 'public'
    dst.mkdir(exist_ok=False)
    files = {}
    for label, items in [('allocations', rows), ('paired', contrasts)]:
        path = dst / (label + '.tsv')
        D.save_rows(path, items)
        files[path.name] = dict(sha256=c.digest(path), rows=len(items))
    D.save_json(
        dst / 'manifest.json', dict(source=c.digest(Path(__file__)), lock=pin, files=files, draws=S.B, seed=S.SEED)
    )
    print('Checked allocation', len(rows), len(contrasts), c.digest(dst / 'manifest.json'))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--seal', required=True)
    with O.L.a.train.threadpool_limits(1):
        review(p.parse_args().seal)
