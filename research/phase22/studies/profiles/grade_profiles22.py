"""Read only the previously reviewed D 100 after a complete signed forecast and policy check."""

import argparse

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import average_precision_score, roc_auc_score

import domain_profiles22 as d
import fit_profiles22 as fit
import policy_profiles22 as policy

KEYS = ('tp', 'hit1', 'hit', 'precision', 'recall', 'map', 'mrr')
MEASURES = ('reports', 'hit1', 'hit10', 'precision', 'recall', 'map10', 'mrr')
SCALE = np.array([100.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
BASE = 'PPB3_retrained'
OUT = d.OUTPUT / 'public'


def verify(seal):
    root = policy.DECISION
    lock = d.get(d.guard(root / 'lock.json', seal))
    assert lock['primary'] == d.PRIMARY and lock['admission'] == policy.PRIORITY and lock['subjects'] == 100
    assert lock['policies'] == 40 and not lock['application_labels'] and lock['prior'] == d.LOCK
    assert lock['remote'] == d.check_remote() and lock['program'] == d.sources(*policy.SOURCE)
    for file, pin in lock['assets'].items():
        assert file in (
            'development.tsv',
            'selection.tsv',
            'prevalence.tsv',
            'ceilings.tsv',
            'covered.tsv',
            'development.npz',
            'forecast.npz',
            'nominees.npz',
            'regimes.npz',
        )
        d.guard(root / file, pin)
    assert len(lock['assets']) == 9
    for name in fit.METHODS:
        a, b, pins = fit.readout(name)
        assert all(lock['models'][file] == value for file, value in pins.items())
        del a, b
    assert len(lock['models']) == 120
    selected = d.old.rows(root / 'selection.tsv')[0]
    assert selected['eligible'] == 'True' and lock['selected'] == selected['method']
    raw = d.old.read(root / 'forecast.npz')
    nominations = d.old.read(root / 'nominees.npz')
    regimes = d.old.read(root / 'regimes.npz')
    assert set(regimes) == set(d.KINDS)
    ref = d.panel(d.APPLY)
    assert d.sig(ref.axis) == lock['axis'] and ref.y is None
    for key, value in d.historical(ref).items():
        np.testing.assert_array_equal(ref.axis[value], raw[key])
    np.testing.assert_array_equal(ref.axis[ref.ids], nominations['chemistry64'])
    assert len(raw) == 40 and all(x.shape == (100, 10) for x in raw.values())
    for values in [*raw.values(), *nominations.values()]:
        assert all(len(set(v)) == len(v) for v in values) and np.isin(values, ref.axis).all()
    for kind in d.KINDS:
        for tag in ('only', 'blend'):
            assert np.array_equal(np.sort(raw[kind + '_' + tag], axis=1), np.sort(raw['phase17'], axis=1))
    close = d.guard(d.old.C / 'clean100/near.npz', 'c56de4ce2cdc143411cfe626a91c5f23eb7f7dae0e2cc2d35439c59a87340772')
    similarity = d.old.read(close, 'sim')['sim'][:, 0]
    return lock, raw, nominations, regimes, similarity


def assessment(raw, truth, archive, metric):
    scores = {BASE: archive[BASE]}
    for method, pred in raw.items():
        results = metric(pred, truth)
        scores[method] = np.column_stack([results[key] for key in KEYS])
        assert scores[method].shape == (100, 7)
    np.testing.assert_allclose(scores['phase17'], archive['XVII_matched'], rtol=0.0, atol=1.0e-12)
    checks = {BASE: (51, 234), 'phase17': (49, 244), 'phase20': (51, None), d.HISTORICAL: (53, 244)}
    for method, (leaders, records) in checks.items():
        assert int(scores[method][:, 1].sum()) == leaders
        if records is not None:
            assert int(scores[method][:, 0].sum()) == records
    return scores


def outcomes(predictions, truth):
    return [set(line) & positive for line, positive in zip(predictions, truth, strict=True)]


def totals(scores, raw, truth, boot, lock):
    rows = []
    controls = scores[BASE]
    phases = scores['phase17']
    changes = {key: data[:, 1] - controls[:, 1] for key, data in scores.items()}
    point = np.column_stack(list(changes.values()))
    simultaneous = np.max(np.abs(boot @ point - point.mean(0)), axis=1)
    radius = float(np.quantile(simultaneous, 0.95))
    original = outcomes(raw['phase17'], truth)
    for name, table in scores.items():
        diff = changes[name]
        plus = int(np.sum(diff > 0))
        minus = int(np.sum(diff < 0))
        low, high = np.quantile(boot @ diff, [0.025, 0.975])
        changed = added = lost = None
        if name in raw:
            changed = int(np.count_nonzero(raw[name][:, 0] != raw['phase17'][:, 0]))
            new = outcomes(raw[name], truth)
            added = sum(len(a - b) for a, b in zip(new, original, strict=True))
            lost = sum(len(b - a) for a, b in zip(new, original, strict=True))
            assert added - lost == int(np.sum(table[:, 0] - phases[:, 0]))
        measures = dict(zip(MEASURES, table.mean(0) * SCALE, strict=True))
        rows.append(
            dict(
                method=name,
                primary=int(name == lock['primary']),
                integrator=int(name == lock['admission']),
                selected=int(name == lock['selected']),
                n=100,
                first=int(table[:, 1].sum()),
                delta=diff.mean(),
                lo=low,
                hi=high,
                sim_lo=diff.mean() - radius,
                sim_hi=diff.mean() + radius,
                only_here=plus,
                only_ppb=minus,
                sign_p=binomtest(plus, plus + minus).pvalue if plus + minus else 1.0,
                leader_changes=changed,
                added_records=added,
                lost_records=lost,
                **measures,
            )
        )
    return rows, radius


def pairs(scores, boot):
    contrasts = [(k, v) for k in scores for v in (BASE, 'phase17', d.HISTORICAL) if k != v]
    contrasts.extend(
        (key + '_' + tag, base + '_' + tag)
        for key, base in (
            ('ordinary', 'population'),
            ('conditioned', 'ordinary'),
            ('masked', 'conditioned'),
            ('masked', 'shuffled'),
        )
        for tag in ('only', 'blend', 'best64', 'admit', 'unrestricted')
    )
    contrasts.extend(
        (key + '_' + tag, base + '_' + tag)
        for key, base in (
            ('structural', 'first'),
            ('profile', 'structural'),
            ('complete', 'profile'),
            ('complete', 'first'),
        )
        for tag in ('fixed', 'open', 'tail')
    )
    rows = []
    for name, base in contrasts:
        change = (scores[name] - scores[base]) * SCALE
        interval = np.quantile(boot @ change, [0.025, 0.5, 0.975], axis=0)
        for j, metric in enumerate(MEASURES):
            low, median, high = interval[:, j]
            rows.append(
                dict(
                    method=name,
                    base=base,
                    metric=metric,
                    n=100,
                    estimate=scores[name][:, j].mean() * SCALE[j],
                    reference=scores[base][:, j].mean() * SCALE[j],
                    delta=change[:, j].mean(),
                    lo=low,
                    median=median,
                    hi=high,
                    increased=int((change[:, j] > 0).sum()),
                    decreased=int((change[:, j] < 0).sum()),
                )
            )
    return rows


def strata(scores, counts, sim, boot, groups):
    condition = {
        'all': np.ones(100, bool),
        'one': counts == 1,
        'two_to_four': (counts > 1) & (counts < 5),
        'five_plus': counts >= 5,
        'under_0.70': sim < 0.70,
        'at_least_0.70': sim >= 0.70,
    }
    assert [int(x.sum()) for x in condition.values()] == [100, 30, 28, 42, 9, 91]
    rows = []
    for key, ids in condition.items():
        denominator = boot @ ids.astype(float)
        usable = denominator > 0
        weights = boot[usable] * ids[None, :] / denominator[usable, None]
        for name, table in scores.items():
            difference = table[:, 1] - scores[BASE][:, 1]
            lo, hi = np.quantile(weights @ difference, [0.025, 0.975])
            values = table[ids]
            rows.append(
                dict(
                    group=key,
                    method=name,
                    n=int(ids.sum()),
                    groups=int((groups @ ids.astype(float) > 0).sum()),
                    true_reports=int(counts[ids].sum()),
                    first=int(values[:, 1].sum()),
                    ppb_first=int(scores[BASE][ids, 1].sum()),
                    delta=difference[ids].mean(),
                    lo=lo,
                    hi=hi,
                    only_here=int(np.sum(difference[ids] > 0)),
                    only_ppb=int(np.sum(difference[ids] < 0)),
                    records=int(values[:, 0].sum()),
                    hit10=values[:, 2].mean(),
                    recall=values[:, 4].mean(),
                    map10=values[:, 5].mean(),
                )
            )
    return rows


def reach(offers, raw, truth):
    rows = []
    prior = outcomes(offers['chemistry64'], truth)

    def measure(name, reported):
        amount = np.array([len(v) for v in reported])
        new = np.array([len(a - b) for a, b in zip(reported, prior, strict=True)])
        lost = np.array([len(b - a) for a, b in zip(reported, prior, strict=True)])
        union = amount + lost
        rows.append(
            dict(
                policy=name,
                n=len(amount),
                reports=int(amount.sum()),
                ceiling=int(np.minimum(amount, 10).sum()),
                reachable=int(np.count_nonzero(amount)),
                outside_64=int(new.sum()),
                lost_from_64=int(lost.sum()),
                union_with_64=int(union.sum()),
                union_reachable=int(np.count_nonzero(union)),
                union_ceiling=int(np.minimum(union, 10).sum()),
            )
        )

    for name, options in {**offers, **raw}.items():
        measure(name, outcomes(options, truth))
    assert rows[0]['policy'] == 'chemistry64' and rows[0]['reports'] == 508 and rows[0]['ceiling'] == 354
    return rows


def calibration(regimes, counts):
    true = (counts > 1).astype(int) + (counts >= 5).astype(int)
    out = []
    for kind, score in regimes.items():
        for k in (0, 1, 2):
            y = (true == k).astype(float)
            p = score[:, k]
            out.append(
                dict(
                    method=kind,
                    profile=k,
                    n=len(true),
                    reported=int(y.sum()),
                    mean=p.mean(),
                    auc=roc_auc_score(y, p),
                    ap=average_precision_score(y, p),
                    brier=np.mean((p - y) ** 2),
                )
            )
    return out


def topk(raw, truth):
    curve = []
    counts = np.array([len(x) for x in truth])
    for name, prediction in raw.items():
        known = np.array([[candidate in y for candidate in row] for row, y in zip(prediction, truth, strict=True)])
        hits = np.cumsum(known, axis=1)
        average = np.cumsum(known * hits / np.arange(1, 11), axis=1)
        for i in range(10):
            curve.append(
                dict(
                    method=name,
                    budget=i + 1,
                    n=100,
                    reports=int(hits[:, i].sum()),
                    hit=float((hits[:, i] > 0).mean()),
                    precision=hits[:, i].mean() / (i + 1),
                    recall=np.mean(hits[:, i] / counts),
                    map=np.mean(average[:, i] / counts),
                )
            )
    return curve


def run(seal):
    assert not (OUT / 'receipt.json').exists()
    lock, raw, offers, regimes, sim = verify(seal)
    import review22 as reader

    assert reader.PPB == BASE and tuple(reader.METRICS) == KEYS
    truth, m, groups, earlier, pins = reader.opening()
    assert m.shape == (6000, 85) and groups.shape == (85, 100)
    boot = (groups.T @ m.T).T
    np.testing.assert_allclose(boot.sum(1), 1.0, atol=1.0e-6, rtol=0.0)
    scores = assessment(raw, truth, earlier, reader.read20.metric)
    rows, radius = totals(scores, raw, truth, boot, lock)
    counts = np.array([len(t) for t in truth])
    products = {
        'metrics.tsv': rows,
        'paired.tsv': pairs(scores, boot),
        'strata.tsv': strata(scores, counts, sim, boot, groups),
        'coverage.tsv': reach(offers, raw, truth),
        'calibration.tsv': calibration(regimes, counts),
        'topk.tsv': topk(raw, truth),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    for name, table in products.items():
        d.old.tab(OUT / name, table)
    d.old.js(
        OUT / 'receipt.json',
        dict(
            lock=seal,
            reader=d.sha(__file__),
            sources=pins,
            draws=len(boot),
            clusters=85,
            primary=lock['primary'],
            admission=lock['admission'],
            selected=lock['selected'],
            methods=len(scores),
            distinct_first_choices=len(set(tuple(v[:, 0]) for v in raw.values())),
            simultaneous_half_width=radius,
            files={name: d.sha(OUT / name) for name in products},
        ),
    )
    for r in rows:
        if r['method'] in (
            BASE,
            d.HISTORICAL,
            'phase17',
            'phase20',
            lock['primary'],
            lock['admission'],
            lock['selected'],
        ):
            d.old.log(r['method'], r['first'], r['reports'], r['map10'])
    d.old.log('checked', d.sha(OUT / 'receipt.json'))


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--seal', required=True)
    with d.old.threadpool_limits(1):
        run(cli.parse_args().seal)
