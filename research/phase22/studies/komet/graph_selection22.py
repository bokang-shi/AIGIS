"""Fixed-workload and AUROC sensitivity across distinct degree, path and consensus alternatives."""

from pathlib import Path
import argparse
import numpy as np
import consensus_core22 as s
import graph_inspect22 as reader
import conditional_resampling22 as stats

c = s.c


def bank(loc, pin):
    assert __debug__ and pin == c.digest(loc / 'lock.json')
    card = c.read(loc / 'lock.json')
    assert card['out'] == c.digest(loc / 'scores.npz') and not card['reviewed']
    with np.load(loc / 'scores.npz', allow_pickle=False) as z:
        values = {k: z[k] for k in z.files}
    assert card['vectors'] == {k: c.vector(x) for k, x in values.items()}
    return card, values


def run(degree, paths, consensus):
    older = s.HOME / 'degreeA/locked'
    root = s.HOME / 'degreePathA'
    card, arr = bank(older, degree)
    newer, values = bank(root / 'locked', paths)
    assert newer['parent'] == degree and newer['labels'] == card['labels'] == c.vector(s.D.validation())
    third, pool = s.check(consensus)
    assert third['labels'] == card['labels']
    registered = {}
    predictions = {}
    masks = {}
    stamps = []
    identical = {}
    for study, record, fields in [('degree', card, arr), ('paths', newer, values), ('consensus', third, pool)]:
        raw, decisions = reader.alignment(record['names'], fields)
        for i, k in enumerate(record['names']):
            sig = c.vector(fields['scores'][:, i])
            if sig in registered:
                first = registered[sig]
                np.testing.assert_array_equal(predictions[first], raw[k])
                np.testing.assert_array_equal(masks[first], decisions[k])
                if k != first:
                    identical[k] = first
                continue
            assert k not in predictions
            registered[sig] = k
            predictions[k] = raw[k]
            masks[k] = decisions[k]
            stamps.append(dict(method=k, series=study, digest=sig))
    assert identical.get('B_anchor') == 'B_both_full'
    # Access the single authorised, previously exposed development panel only now.
    y = reader.checked_labels()
    _, t, g, _ = s.D.packet()
    point, draws = stats.population(predictions, masks, y, (g[s.T :], t[s.T :]), s.V)
    comparisons = [(k, 'Komet') for k in predictions if k != 'Komet']
    effects = reader.effects(point, draws, comparisons)
    raw = [r for r in effects if r['metric'] in ('auc', 'reports_1629')]
    uniform = []
    for measure in ['auc', 'reports_1629']:
        uniform.extend(reader.envelope(point, draws, comparisons, measure))
    for row in uniform:
        if row['method'] in ('graph_walk', 'dual_walk', 'B_graph_dispersion'):
            print(row['method'], row['metric'], *(round(row[k], 5) for k in ('difference', 'low', 'high')))
    receipt = dict(
        degree=degree,
        paths=paths,
        consensus=consensus,
        algorithm=c.digest(Path(__file__)),
        alternatives=len(comparisons),
        criteria=['auc', 'reports_1629'],
        repeated=identical,
    )
    reader.write_tables(root / 'selection', dict(unique=stamps, paired=raw, simultaneous=uniform), receipt)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--degree', required=True)
    ap.add_argument('--paths', required=True)
    ap.add_argument('--consensus', required=True)
    run(**vars(ap.parse_args()))
