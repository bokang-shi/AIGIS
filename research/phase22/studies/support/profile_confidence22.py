"""Attribute full-roster policy changes to fixed affinity strata. No changed cutoffs."""

import argparse
from importlib import import_module
from pathlib import Path
import numpy as np

import review_confidence22 as trial

L, S = trial.L, trial.shared.S
D = L.D
N, V = L.TE, L.VA
STRATA = ('below_015', '015_to_below_045', '045_or_above', 'at_least_015', 'overall')
METHODS = (
    'Komet',
    'AIGIS',
    'A_support',
    'H_A_cautious',
    'H_B_cautious',
    'network_mean',
    'combined_lower',
    'large_lower',
    *trial.DIRECT,
    *trial.SENS,
)
SEED = 613490
FIELDS = ('calls', 'reports', 'sampled', 'precision', 'recall', 'precision_contribution', 'recall_contribution')


def masks(groups):
    return [groups == j for j in range(3)] + [groups >= 1, np.ones(len(groups), bool)]


def snapshot(weight, y, flags, groups):
    use = masks(groups)
    total = weight @ flags
    pos = weight @ y
    hits = (weight * y) @ flags
    precision = hits / total
    recall = hits / pos[:, None]
    mean = precision[:, :1]
    n = len(y)
    scale = n / weight.sum(1, keepdims=True)
    values = []
    for which in use:
        calls = (weight * which) @ flags
        report = (weight * (which * y)) @ flags
        local = np.divide(report, calls, out=np.full_like(report, np.nan), where=calls > 0)
        q = report / (weight @ (which * y))[:, None]
        # Each stratum contributes its net reports minus a reference precision charge on extra calls.
        # The denominator stays fixed to the candidate's full number of calls.
        a = (report - report[:, :1] - mean * (calls - calls[:, :1])) / total
        b = (report - report[:, :1]) / pos[:, None]
        values.append(np.stack([scale * calls, scale * report, scale * (calls - report), local, q, a, b], axis=-1))
    out = np.stack(values, axis=1)
    np.testing.assert_allclose(out[:, :3, :, -2].sum(1), precision - mean, atol=1e-12)
    np.testing.assert_allclose(out[:, :3, :, -1].sum(1), recall - recall[:, :1], atol=1e-12)
    return out


def read(card, values, y, d, t):
    assert y.sum() == 2578 and len(y) == N
    cols = [card['methods'].index(k) for k in METHODS]
    flags = values['decisions'][:, 0, cols].reshape(N, -1).astype('d')
    score = values['scores'][V:, cols]
    strata = values['affinity'][-N:]
    assert flags.shape == score.shape and flags[:, 0].sum() == 1629
    point = snapshot(np.ones((1, N)), y, flags, strata)[0]
    rep = []
    rng = np.random.default_rng(SEED)
    for j in range(0, S.B, S.BLOCK):
        rep.append(snapshot(S.product(d, t, rng), y, flags, strata))
    results = np.concatenate(rep)
    out = []
    budget = []
    for j, (label, subset) in enumerate(zip(STRATA, masks(strata), strict=True)):
        n = int(subset.sum())
        k = int(flags[subset, 0].sum())
        if j < 3:
            assert k == (8, 406, 1215)[j]
        for i, m in enumerate(METHODS):
            fixed = L.old.L.calls(score[subset, i], k)
            y0 = y[subset]
            reports = y0 @ fixed
            if i == 0:
                np.testing.assert_array_equal(fixed, flags[subset, 0])
            base = dict(
                method=m,
                stratum=label,
                n=n,
                positive=int(y0.sum()),
                proteins=len(np.unique(t[subset])),
                connectivities=len(np.unique(d[subset])),
            )
            budget.append(
                dict(
                    base,
                    scope='retrospective_stratum_workload',
                    calls=k,
                    reports=reports,
                    sampled=k - reports,
                    precision=reports / k,
                    recall=reports / y0.sum(),
                )
            )
            for c, f in enumerate(FIELDS):
                sample = results[:, j, i, c] - results[:, j, 0, c]
                usable = np.isfinite(sample)
                delta = point[j, i, c] - point[j, 0, c]
                lo, med, hi = np.quantile(sample[usable], [0.025, 0.5, 0.975]) if usable.any() else ('', '', '')
                out.append(
                    dict(
                        base,
                        metric=f,
                        candidate=point[j, i, c] if np.isfinite(point[j, i, c]) else '',
                        reference=point[j, 0, c],
                        difference=delta if np.isfinite(delta) else '',
                        low=lo,
                        median=med,
                        high=hi,
                        valid=int(usable.sum()),
                        draws=len(usable),
                    )
                )
    return out, budget


def run(pin):
    card, values = L.restore(pin)
    engine = import_module('f5_review')
    y, d, t = engine.reviewed()
    rows, quota = read(card, values, y, d, t)
    folder = L.r.REPORT / 'affinity'
    folder.mkdir(exist_ok=False)
    files = {}
    for name, table in [('decomposition', rows), ('stratum_budget', quota)]:
        path = folder / (name + '.tsv')
        D.save_rows(path, table)
        files[path.name] = dict(rows=len(table), sha256=D.digest(path))
    D.save_json(
        folder / 'manifest.json',
        dict(
            seal=pin,
            source=D.digest(Path(__file__)),
            draws=S.B,
            seed=SEED,
            review_source=D.PINNED['review']['test.csv']['sha256'],
            development_only=True,
            files=files,
        ),
    )
    for row in rows:
        if row['method'] in ('H_B_cautious', 'A_support', 'network_mean') and row['metric'] == 'precision_contribution':
            print(row['method'], row['stratum'], *[round(row[k], 6) for k in ['difference', 'low', 'high']])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--seal', required=True)
    with L.threadpool_limits(1):
        run(p.parse_args().seal)
