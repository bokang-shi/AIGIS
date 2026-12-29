"""Grade the retrospective C2 breadth gate after forecast and evidence checks."""

import argparse
import numpy as np
import guard_profiles22 as g
import grade_profiles22 as grade

d = g.d
OUT = d.OUTPUT / 'guard_review'


def check(seal):
    assert __debug__ and not (OUT / 'receipt.json').exists()
    lock = d.get(d.guard(g.DECISION / 'lock.json', seal))
    assert lock['prior'] == g.SEAL and lock['source'] == d.sources(*g.SOURCE)
    assert lock['primary'] == g.PRIMARY and lock['admission'] == g.TAIL
    assert not lock['application_labels'] and lock['subjects'] == 100 and lock['policies'] == 10
    for name, pin in lock['assets'].items():
        d.guard(g.DECISION / name, pin)
    prior = g.verify()
    assert prior['remote'] == lock['remote']
    head = d.old.rows(g.DECISION / 'selection.tsv')[0]
    assert head['eligible'] == 'True' and head['method'] == lock['selected']
    app = d.panel(d.APPLY)
    assert app.y is None and d.sig(app.axis) == lock['axis']
    choices, _ = g.propose(app)
    values = d.old.read(g.DECISION / 'forecast.npz')
    assert len(values) == len(choices) == 10
    for name, pred in choices.items():
        np.testing.assert_array_equal(values[name], app.axis[pred])
    close = d.guard(d.old.C / 'clean100/near.npz', 'c56de4ce2cdc143411cfe626a91c5f23eb7f7dae0e2cc2d35439c59a87340772')
    similarity = d.old.read(close, 'sim')['sim'][:, 0]
    return lock, values, similarity


def pairs(scores, boot):
    rows = []
    for key in scores:
        if key == grade.BASE:
            continue
        for base in (grade.BASE, 'phase17', d.HISTORICAL, 'ordinary_admit', 'agree_all'):
            if key == base:
                continue
            diff = (scores[key] - scores[base]) * grade.SCALE
            lo, hi = np.quantile(boot @ diff, [0.025, 0.975], axis=0)
            for j, metric in enumerate(grade.MEASURES):
                rows.append(
                    dict(
                        method=key,
                        base=base,
                        metric=metric,
                        delta=diff[:, j].mean(),
                        low=lo[j],
                        high=hi[j],
                        increased=int((diff[:, j] > 0).sum()),
                        decreased=int((diff[:, j] < 0).sum()),
                    )
                )
    return rows


def run(seal):
    lock, raw, sim = check(seal)
    import review22 as reader

    assert reader.PPB == grade.BASE and tuple(reader.METRICS) == grade.KEYS
    truth, m, groups, earlier, pins = reader.opening()
    assert m.shape == (6000, 85) and groups.shape == (85, 100)
    boot = (groups.T @ m.T).T
    np.testing.assert_allclose(boot.sum(1), 1.0, rtol=0.0, atol=1.0e-6)
    scores = grade.assessment(raw, truth, earlier, reader.read20.metric)
    for key, ref in {'ordinary_admit': (53, 254), 'conditioned_admit': (51, 254), 'phase20': (51, 245)}.items():
        assert tuple(scores[key].sum(0)[:2][::-1]) == ref
    np.testing.assert_array_equal(scores['guard_first'][:, 1], scores[g.PRIMARY][:, 1])
    np.testing.assert_array_equal(scores[g.TAIL][:, 0], scores[g.PRIMARY][:, 0])
    counts = np.array([len(t) for t in truth])
    rows, radius = grade.totals(scores, raw, truth, boot, lock)
    tables = {
        'metrics.tsv': rows,
        'paired.tsv': pairs(scores, boot),
        'strata.tsv': grade.strata(scores, counts, sim, boot, groups),
    }
    OUT.mkdir(exist_ok=True)
    for name, values in tables.items():
        import csv, io

        output = io.StringIO(newline='')
        writer = csv.DictWriter(output, list(values[0]), delimiter='\t')
        writer.writeheader()
        writer.writerows(values)
        path = OUT / name
        if path.exists():
            assert path.read_bytes() == output.getvalue().encode('utf8')
        else:
            d.old.tab(path, values)
    receipt = dict(
        files={name: d.sha(OUT / name) for name in tables},
        reader=d.sources('review_guard22.py', 'grade_profiles22.py'),
        panels=pins,
        draws=len(boot),
        groups=groups.shape[0],
        simultaneous_half_width=radius,
        lock=seal,
    )
    d.old.js(OUT / 'receipt.json', receipt)
    print('Grade', d.sha(OUT / 'receipt.json'))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--seal', required=True)
    with d.old.threadpool_limits(1):
        run(p.parse_args().seal)
