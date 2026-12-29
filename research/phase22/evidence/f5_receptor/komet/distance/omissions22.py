"""Check pooled allocation arithmetic independently, then remove low-similarity receptors one at a time."""

from pathlib import Path
import argparse, json
import numpy as np
import receptor_distance22 as r


def take(s, k):
    assert 0 < k < len(s)
    level = np.partition(s, len(s) - k)[-k]
    high = s > level
    tie = s == level
    weights = high.astype(float) + tie * ((k - high.sum()) / tie.sum())
    np.testing.assert_allclose(weights.sum(), k)
    return weights


def stats(score, flag, y, low):
    s = score[low]
    outcome = y[low]
    target = score[low & (y == 1)]
    other = np.sort(score[low & (y == 0)])
    left = np.searchsorted(other, target, 'left')
    right = np.searchsorted(other, target, 'right')
    auc = (left + right).mean() / (2 * len(other))
    global_choice = take(score, r.BUDGET)
    return dict(
        auc=auc,
        threshold_recall=flag[low & (y == 1)].mean(),
        global_calls=global_choice[low].sum(),
        global_reports=global_choice[low] @ outcome,
        local_reference=take(s, 8) @ outcome,
        local_graph=take(s, 175) @ outcome,
        local_proportional=take(s, 422) @ outcome,
    )


def run(graph, strata, core, review, dst):
    assert __debug__
    proof = json.loads((dst / 'receipt.json').read_bytes())
    assert proof['inputs'] == r.PINS and proof['draws'] == 4096
    assert proof['source'] == r.sha(Path(r.__file__))
    for k, m in proof['files'].items():
        assert r.sha(dst / k) == m['sha256']
    older = {x['method']: x for x in r.content(dst / 'scores.tsv') if x['similarity'] == 'below_015'}
    scores, flags, ref, y, drug, protein, labels, summary, detail = r.inputs(graph, strata, core, review)
    low = labels == 0
    ids = np.unique(protein[low])
    assert len(ids) == 155 and np.all([np.sum(low & (protein != u)) > 422 for u in ids])

    def read(mask):
        panel = {}
        for k, name in enumerate(r.METHODS):
            panel[name] = stats(scores[mask, k], flags[mask, k], y[mask], low[mask])
        return panel

    all_data = read(np.ones(len(y), bool))
    for name, items in all_data.items():
        for key, value in items.items():
            np.testing.assert_allclose(value, float(older[name][key]), atol=1e-10)
    samples = [read(protein != j) for j in ids]
    rows = []
    for name in r.METHODS[1:]:
        for k in all_data[name]:
            effect = all_data[name][k] - all_data['Komet'][k]
            diffs = np.array([s[name][k] - s['Komet'][k] for s in samples])
            rows.append(
                dict(
                    method=name,
                    reference='Komet',
                    metric=k,
                    omissions=len(samples),
                    observed=effect,
                    positive=int((diffs > 1e-9).sum()),
                    ties=int((abs(diffs) <= 1e-9).sum()),
                    low=diffs.min(),
                    median=np.median(diffs),
                    high=diffs.max(),
                )
            )
    file = dst / 'omissions.tsv'
    assert not file.exists() and len(rows) == 21
    r.table(file, rows)
    print('Verified 28 weighted comparisons and 155 individual omissions', r.sha(file))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('graph', 'strata', 'core', 'review', 'dst'):
        p.add_argument(key, type=Path)
    run(**vars(p.parse_args()))
