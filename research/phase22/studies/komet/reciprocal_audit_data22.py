"""Supplemental exposure, opportunity and cold-subgroup audits on the same F5 score lock."""

import argparse
from importlib import import_module
from pathlib import Path

import numpy as np
import reciprocal_issue22 as L
import review_family22 as family

c, D, T, V, N, S = L.c, L.D, L.T, L.V, L.N, L.S
AXES = ('reported', 'precision', 'recall')
GRID = tuple(sorted(set([*L.shared.COSTS, 2182] + [int((p * N + 50) // 100) for p in range(5, 96, 5)])))
METHODS = (
    'Komet',
    'H_B_cautious',
    'B_both_full',
    'A_both_full',
    'mean',
    'scores',
    'support',
    'shuffled',
    'rank',
    'tail',
    'ensemble',
)
REFERENCES = ('Komet', 'B_both_full')


def check_identity():
    d, t, g, y = D.packet()
    with np.load(D.check('core', 'protein.npz'), allow_pickle=False) as z:
        seq = z['seq']
        assert len(set(seq)) == 2181 == len({str(s).upper().strip() for s in seq})
        assert np.all(z['valid']) and all(len(k) == 14 for k in z['connect'])
        assert len(np.unique(z['sm'])) == 4510
        scaffold = np.unique(z['scaffold'], return_inverse=True)[1].ravel()[d]
        nonempty = z['scaffold'][d] != ''
    assert t.max() < len(seq)
    identities = {
        'protein': t,
        'smiles': d,
        'connectivity': g,
        'scaffold': scaffold,
        'smiles_target': d * len(seq) + t,
        'connectivity_target': g * len(seq) + t,
    }
    earlier = {'train': slice(0, T), 'validation': slice(T, T + V), 'train_and_validation': slice(0, T + V)}
    later = {'validation': slice(T, T + V), 'development': slice(T + V, None)}
    record = []
    for axis, key in identities.items():
        for x, known in earlier.items():
            for z, q in later.items():
                if z == 'validation' and x != 'train':
                    continue
                mask = nonempty if axis == 'scaffold' else np.ones(len(t), bool)
                available = key[known][mask[known]]
                selected = key[q][mask[q]]
                hit = np.isin(selected, available)
                if axis in ('protein', 'smiles_target', 'connectivity_target') and z == 'development':
                    assert int(hit.sum()) == 0
                record.append(
                    dict(
                        axis=axis,
                        source=x,
                        destination=z,
                        source_rows=len(available),
                        source_distinct=len(np.unique(available)),
                        issued=len(selected),
                        issued_distinct=len(np.unique(selected)),
                        seen_rows=int(hit.sum()),
                        seen_distinct=len(np.unique(selected[hit])),
                        absent_rows=int((~hit).sum()),
                        absent_distinct=len(np.unique(selected[~hit])),
                    )
                )
    unknown = lambda x: ~np.isin(x[-N:], x[:T])
    unseen = lambda x: ~np.isin(x[-N:], x[:-N])
    dm = unknown(d)
    gc = unknown(g)
    clean = unseen(g)
    assert np.all(dm >= gc) and np.all(gc >= clean)
    unique = np.ones(N, bool)
    combined = g[-N:] * len(seq) + t[-N:]
    first = np.unique(combined, return_index=True)[1]
    unique[:] = False
    unique[first] = True
    subsets = {
        'same_SMILES_training': ~dm,
        'new_string_known_connectivity_training': dm & ~gc,
        'connectivity_in_validation_only': gc & ~clean,
        'connectivity_in_neither': clean,
        'novel_SMILES_training': dm,
        'novel_connectivity_training': gc,
        'novel_SMILES_train_and_validation': unseen(d),
        'nonempty_scaffold_unseen_training': nonempty[-N:] & unknown(scaffold),
        'nonempty_scaffold_in_neither': nonempty[-N:] & unseen(scaffold),
        'first_per_connectivity_target': unique,
        'all_records': np.ones(N, bool),
    }
    assert np.all(np.stack(list(subsets.values())[:4]).sum(0) == 1)
    return record, subsets


def certification():
    p = L.train.f.packet()
    groups = L.train.f.partitions(p)
    a, b, t, g = p['first'], p['second'], p['t'], p['g']
    details = []
    for (i, j), (training, receiving) in groups.items():
        target = receiving[receiving >= T + V]
        validate = receiving[receiving < T + V]
        calibration = np.flatnonzero((a[:T] != i) & (b[:T] != j))
        included = []
        for x in L.train.f.trace(p, groups, i, j):
            l, k = x['donor_A'], x['donor_B']
            donor = groups[l, k][0]
            sides = [np.flatnonzero((a[:T] != i) & (b[:T] != k)), np.flatnonzero((a[:T] != l) & (b[:T] != j))]
            for keep in sides:
                assert not np.intersect1d(t[keep], t[donor]).size
                assert not np.intersect1d(t[keep], t[receiving]).size
            overlap = np.intersect1d(*sides)
            combined = np.union1d(*sides)
            assert np.intersect1d(calibration, combined).size == len(calibration) - len(donor)
            details.append(
                dict(
                    A=i,
                    B=j,
                    source_A=l,
                    source_B=k,
                    calibration_rows=len(calibration),
                    donor_rows=len(donor),
                    forecast_weight=len(donor) / len(calibration),
                    receiving_development=len(target),
                    receiving_validation=len(validate),
                    overlap_receiving_receptors=0,
                    overlap_own_calibration_receptors=0,
                    left_right_shared_rows=len(overlap),
                    other_calibration_rows_reused=len(calibration) - len(donor),
                    receiving_molecule_seen_either=int(np.isin(g[target], g[combined]).sum()),
                    receiving_molecule_seen_calibration=int(np.isin(g[target], g[calibration]).sum()),
                )
            )
            included.extend([len(donor)])
        assert sum(included) == len(calibration)
        assert not np.intersect1d(t[calibration], t[receiving]).size
    assert len(details) == 400
    return details


def cold(card, arr, y, d, t, engine, part):
    rows = []
    for name, use in part.items():
        n = int(use.sum())
        positives = y[use]
        assert n > 0
        for method in METHODS:
            j = card['names'].index(method)
            scores = arr['scores'][V:, j][use]
            flags = arr['flags'][j, V:][use]
            entry = family.simple_class(positives, scores, flags)
            row = dict(
                method=method, subgroup=name, molecules=len(np.unique(d[use])), proteins=len(np.unique(t[use])), **entry
            )
            for slot, k in enumerate(L.shared.COSTS):
                count = (k * n + N // 2) // N
                local = S.L.calls(scores, count)
                global_calls = arr['weights'][j, slot][use]
                row['global_calls_' + str(k)] = global_calls.sum()
                row['global_reports_' + str(k)] = global_calls @ positives
                row['local_calls_' + str(k)] = count
                row['local_reports_' + str(k)] = local @ positives
            rows.append(row)
    for method in METHODS:
        observed = [r for r in rows if r['method'] == method]
        total = observed[-1]
        for label in ('n', 'calls', 'reports', 'unreported', 'global_calls_1629', 'global_reports_1629'):
            assert abs(sum(r[label] for r in observed[:4]) - total[label]) < 1e-8
    return rows


def curves(card, arr, y, d, t, engine, draws=S.B):
    rng = np.random.default_rng(S.SEED)
    orders = {k: engine.rank(arr['scores'][V:, card['names'].index(k)]) for k in METHODS}
    fraction = np.array(GRID) / N
    point = {k: engine.allocation(s, np.ones((1, N)), y, fraction)[0] for k, s in orders.items()}
    samples = {k: [] for k in orders}
    _, target, molecule, _ = D.packet()
    np.testing.assert_array_equal(target[-N:], t)
    np.testing.assert_array_equal(
        np.unique(molecule[-N:], return_inverse=True)[1], np.unique(d, return_inverse=True)[1]
    )
    assert draws % S.BLOCK == 0
    for _ in range(0, draws, S.BLOCK):
        w = S.product(molecule[T:], target[T:], rng)[:, V:]
        for name, s in orders.items():
            samples[name].append(engine.allocation(s, w, y, fraction))
    arrays = {k: np.concatenate(v, axis=0) for k, v in samples.items()}
    raw = []
    pairs = []
    for method in METHODS:
        for j, budget in enumerate(GRID):
            precision, recall, hit = point[method][j]
            raw.append(
                dict(
                    method=method,
                    budget=budget,
                    coverage=budget / N,
                    recovered=hit,
                    unreported=budget - hit,
                    precision=precision,
                    recall=recall,
                )
            )
        for reference in REFERENCES:
            if method == reference:
                continue
            diff = arrays[method] - arrays[reference]
            lo, med, hi = np.quantile(diff, [0.025, 0.5, 0.975], axis=0)
            for j, budget in enumerate(GRID):
                for i, label in enumerate(('precision', 'recall', 'reports')):
                    pairs.append(
                        dict(
                            method=method,
                            reference=reference,
                            budget=budget,
                            metric=label,
                            observed=point[method][j, i],
                            baseline=point[reference][j, i],
                            difference=point[method][j, i] - point[reference][j, i],
                            low=lo[j, i],
                            median=med[j, i],
                            high=hi[j, i],
                            draws=draws,
                        )
                    )
    return raw, pairs


def run(seal):
    card, arr = L.check(seal)
    overlap, part = check_identity()
    reused = certification()
    engine = import_module('f5_review')
    y, d, t = engine.reviewed()
    assert len(y) == N and y.sum() == 2578
    rows = cold(card, arr, y, d, t, engine, part)
    plot, paired = curves(card, arr, y, d, t, engine)
    output = L.ROOT / 'exposure'
    output.mkdir(exist_ok=False)
    files = {}
    for name, table in (
        ('overlap', overlap),
        ('references', reused),
        ('subsets', rows),
        ('curves', plot),
        ('paired', paired),
    ):
        location = output / (name + '.tsv')
        D.save_rows(location, table)
        files[location.name] = dict(sha256=c.digest(location), rows=len(table))
    D.save_json(
        output / 'manifest.json',
        dict(
            source=c.digest(Path(__file__)),
            method=seal,
            files=files,
            inspection='retrospective, after the three original budgets were graded',
            draws=S.B,
        ),
    )
    print('Verified overlap and prediction envelopes', c.digest(output / 'manifest.json'))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--seal', required=True)
    with L.a.train.threadpool_limits(1):
        run(p.parse_args().seal)
