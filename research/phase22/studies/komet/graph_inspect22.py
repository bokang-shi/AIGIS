"""Small reproducible bootstrap and opportunity analysis for the protected graph controls."""

from pathlib import Path
import argparse
import csv
import numpy as np
import conditional_resampling22 as stat
import graph_controls22 as L

T, V, N, c, D = L.T, L.V, L.N, L.c, L.D


def checked_labels():
    # Independent order check after a verified forecast and threshold seal.
    file = D.check('review', 'test.csv')
    with file.open('r', encoding='utf-8-sig', newline='') as f:
        rows = [(r['SMILES'], r['Target Sequence'], float(r['Label'])) for r in csv.DictReader(f)]
    assert len(rows) == N
    with np.load(D.check('core', 'protein.npz'), allow_pickle=False) as z:
        x, t = z['drug'][-N:], z['t'][-N:]
        for j, item, idx in [(0, 'sm', x), (1, 'seq', t)]:
            values = z[item]
            assert all(row[j] == values[q] for row, q in zip(rows, idx, strict=True))
            del values
        assert len(np.unique(z['connect'][x])) == 2882 and len(np.unique(t)) == 436
    y = np.asarray([r[2] for r in rows])
    assert set(np.unique(y)) == {0.0, 1.0} and y.sum() == 2578
    return y


def alignment(names, arr):
    assert len(names) == len(set(names)) == len(arr['cut'])
    scores = {k: arr['scores'][V:, j] for j, k in enumerate(names)}
    flags = {k: arr['flags'][j, V:].astype(float) for j, k in enumerate(names)}
    for j, k in enumerate(names):
        np.testing.assert_array_equal(flags[k], scores[k] >= arr['cut'][j])
    return scores, flags


def levels(names, budgets, arr, y):
    scores, flags = alignment(names, arr)
    records = []
    cost = []
    ones = np.ones((1, N))
    for j, k in enumerate(names):
        x = scores[k]
        p = flags[k]
        auc, ap, precision, recall, mcc, brier, hits = stat.metrics((x, stat.take(x), p), y, ones)[0]
        tp = int(y @ p)
        calls = int(p.sum())
        assert abs(precision - tp / calls) < 1e-12 and abs(recall - tp / y.sum()) < 1e-12
        reported = arr['weights'][j] @ y
        assert abs(reported[budgets.index(1629)] - hits) < 1e-8
        if k == 'Komet':
            assert tp == 1540 and calls == 1629
            brier = loss = 'na'
        else:
            assert 0 < x.min() and x.max() < 1
            loss = -np.mean(y * np.log(x) + (1 - y) * np.log1p(-x))
        row = dict(
            method=k,
            n=N,
            reported=int(y.sum()),
            sampled=N - int(y.sum()),
            cut=arr['cut'][j],
            calls=calls,
            tp=tp,
            false_calls=calls - tp,
            misses=int(y.sum()) - tp,
            auc=auc,
            ap=ap,
            precision=precision,
            recall=recall,
            mcc=mcc,
            brier=brier,
            log_loss=loss,
            reports_1629=hits,
            reports_1842=reported[budgets.index(1842)],
            reports_2338=reported[budgets.index(2338)],
        )
        records.append(row)
        print(
            k,
            'AUROC %.6f AP %.6f precision %.6f recall %.6f fixed %.3f' % (auc, ap, precision, recall, hits),
            flush=True,
        )
        for n, w, count in zip(budgets, arr['weights'][j], reported, strict=True):
            assert abs(w.sum() - n) < 1e-8
            cost.append(
                dict(
                    method=k,
                    calls=n,
                    reports=count,
                    sampled=n - count,
                    precision=count / n,
                    recall=count / y.sum(),
                    fractional=int(np.sum((w > 0) & (w < 1))),
                )
            )
    return dict(summary=records, workload=cost)


def effects(raw, panel, pairs):
    rows = []
    for a, b in pairs:
        delta = panel[a] - panel[b]
        lo, med, hi = np.quantile(delta, [0.025, 0.5, 0.975], axis=0)
        for i, k in enumerate(stat.MEASURES):
            if k == 'brier' and 'Komet' in (a, b):
                continue
            estimate = raw[a][i] - raw[b][i]
            rows.append(
                dict(
                    method=a,
                    reference=b,
                    metric=k,
                    n=N,
                    draws=stat.REPLICATES,
                    observed=raw[a][i],
                    baseline=raw[b][i],
                    difference=estimate,
                    low=lo[i],
                    median=med[i],
                    high=hi[i],
                )
            )
    return rows


def envelope(raw, panel, pairs, metric):
    # Centred studentized maximum over the indicated fixed family.
    index = stat.MEASURES.index(metric)
    val = np.asarray([raw[a][index] - raw[b][index] for a, b in pairs])
    deviations = np.column_stack([panel[a][:, index] - panel[b][:, index] for a, b in pairs]) - val
    se = np.std(deviations, axis=0, ddof=1)
    active = se > 1e-12
    assert active.any()
    q = np.quantile(np.max(abs(deviations[:, active] / se[active]), axis=1), 0.95)
    return [
        dict(
            method=a,
            reference=b,
            metric=metric,
            draws=stat.REPLICATES,
            comparisons=len(pairs),
            nonconstant=int(active.sum()),
            difference=point,
            spread=spread,
            critical=q,
            low=point - q * spread,
            high=point + q * spread,
        )
        for (a, b), point, spread in zip(pairs, val, se, strict=True)
    ]


def inference(names, arr, pairs, y, family):
    scores, flags = alignment(names, arr)
    _, t, g, _ = D.packet()
    raw, panel = stat.population(scores, flags, y, (g[T:], t[T:]), V)
    rows = effects(raw, panel, pairs)
    adjusted = []
    for metric in ['auc', 'reports_1629']:
        adjusted.extend(envelope(raw, panel, family, metric))
    return dict(paired=rows, simultaneous=adjusted)


def write_tables(dst, tables, provenance):
    assert not dst.exists() and not dst.is_relative_to(c.HERE)
    assert all(all(list(v) == list(rows[0]) for v in rows) for rows in tables.values())
    dst.mkdir(parents=True)
    files = {}
    for name, rows in tables.items():
        p = dst / (name + '.tsv')
        D.save_rows(p, rows)
        files[p.name] = dict(sha256=c.digest(p), rows=len(rows))
    D.save_json(
        dst / 'manifest.json',
        dict(
            **provenance,
            reader=c.digest(Path(__file__)),
            bootstrap=c.digest(Path(stat.__file__)),
            files=files,
            development=True,
            labels=D.PINNED['review']['test.csv']['sha256'],
            seed=stat.SEED,
            groups=['connectivity', 'protein'],
        ),
    )
    print('Verified', len(tables), 'tables', sum(len(r) for r in tables.values()), c.digest(dst / 'manifest.json'))


def grade(kind, pin, mode):
    card, arr = L.check(kind, pin)
    y = checked_labels()
    if mode == 'public':
        tables = levels(card['names'], card['budgets'], arr, y)
        tables['validation'] = card['development']
    else:
        pairs = card['comparisons']
        tables = inference(card['names'], arr, pairs, y, pairs)
    dest = L.path(kind).parent / mode
    write_tables(dest, tables, dict(kind=kind, decision=pin, models=card['models'], source=card['source']))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('kind', choices=list(L.DIRECTORY))
    p.add_argument('mode', choices=['public', 'intervals'])
    p.add_argument('--seal', required=True)
    args = p.parse_args()
    grade(args.kind, args.seal, args.mode)
