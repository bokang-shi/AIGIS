"""Extract exact paired counts and exposure denominators from signed development tables."""

import csv
import argparse
from pathlib import Path
import numpy as np
import locks_repeat22 as L

h, cfg, D = L.h, L.cfg, L.D
TR, V, N = h.tr, h.v, h.n
EXPECTED = (
    'B_both_full',
    'B_both_half',
    'B_r0s0_half',
    'A_both_full',
    'B_r0s0_full',
    'A_both_half',
    'Komet',
)
DESIGN = {
    'Komet': 'historical_AP_choice_three_starts',
    'B_both_full': 'repeat_primary_after_earlier_development_inspection',
    'B_both_half': 'repeat_secondary_form_of_grouped_validation_selection',
    'B_r0s0_half': 'original_grouped_validation_selection',
    'B_r0s0_full': 'original_postinspection_choice',
    'A_both_full': 'repeat_opposite_outer_allocation',
    'A_both_half': 'opposite_outer_half_sensitivity',
    'H_B_cautious': 'original_six_bank_reference',
}


def table(folder, name):
    scope = 'public'
    if name in ('uncertainty', 'fixed_work', 'equal_reports'):
        scope = 'intervals'
    file = name + '.tsv'
    manifest = cfg.load(folder / scope / 'manifest.json')
    assert manifest['seal'] == cfg.sha(folder / 'locked/lock.json')
    assert manifest['files'][file]['sha256'] == cfg.sha(folder / scope / file)
    with (folder / scope / file).open(encoding='utf8') as fp:
        return list(csv.DictReader(fp, delimiter='\t'))


def filtered(rows, **criteria):
    return [q for q in rows if all(q[k] == x for k, x in criteria.items())]


def policy(earlier, z, raw):
    d, t, g, y = D.packet()
    assert np.array_equal(t, earlier['t'])
    with np.load(D.check('core', 'komet/protein_inputs.npz'), allow_pickle=False) as f:
        readable = f['x'].any(1)
    with np.load(D.check('core', 'komet/protein_frozen.npz'), allow_pickle=False) as f:
        assert list(f['seed']) == [7931, 9141, 9151] and f['expo'] == f['all_exp'][np.argmax(f['curve'])] == -5
        assert len(f['curve']) == 14
        baseline = f['score'].mean(0).astype('d')
    np.testing.assert_array_equal(baseline, z['scores'][:, raw['methods'].index('Komet')])
    assert readable[d].all()
    assert len(np.unique(g[-N:])) == 2882 and len(np.unique(t[-N:])) == 436
    assert np.isin(t[TR : TR + V], t[:TR]).sum() == 2767 and not np.isin(t[-N:], t[:TR]).any()
    refs = []
    panels = []
    for who in ('A', 'B', 'Komet'):
        if who == 'Komet':
            membership = np.zeros(len(t), 'i4')
            inner = np.zeros(len(t), 'i4')
        else:
            membership = earlier[who][t]
            inner = earlier['A' if who == 'B' else 'B'][t]
        unique = np.arange(TR)
        lengths = []
        for i in np.unique(membership):
            recipients = np.flatnonzero(membership[TR:] == i) + TR
            valid = recipients[recipients < TR + V]
            assessment = recipients[recipients >= TR + V]
            eligible = np.ones(TR, bool) if who == 'Komet' else membership[:TR] != i
            categories = (-1,) if who == 'Komet' else (-1, 0, 1, 2, 3, 4)
            take = []
            for j in categories:
                fit = unique[eligible & ((inner[:TR] != j) if j >= 0 else True)]
                overlap = int(np.isin(t[valid], t[fit]).sum())
                assert not np.isin(t[assessment], t[fit]).any()
                if who != 'Komet':
                    assert overlap == 0
                take.append(len(fit))
                key = 'all' if who == 'Komet' else str(i)
                refs.append(
                    dict(
                        direction=who,
                        outer=key,
                        inner='outer_only' if j < 0 else j,
                        training=len(fit),
                        reports=int(y[fit].sum()),
                        proteins=len(np.unique(t[fit])),
                        ligands=len(np.unique(d[fit])),
                        validation=len(valid),
                        assessment=len(assessment),
                        validation_exact_protein=overlap,
                        assessment_exact_protein=0,
                        ordered_training_sha256=cfg.sig(fit.astype('i4')),
                    )
                )
            lengths.append(take)
        counts = np.array(lengths)
        for phase, subset in (('validation', membership[TR : TR + V]), ('assessment', membership[-N:])):
            usable = counts[subset]
            groups = usable.shape[1]
            volume = usable[:, 1:].mean() if groups > 1 else 0.0
            panels.append(
                dict(
                    direction=who,
                    panel=phase,
                    pairs=len(subset),
                    banks_per_pair=groups,
                    primary_train_min=int(usable[:, 0].min()),
                    primary_train_max=int(usable[:, 0].max()),
                    primary_train_mean=float(usable[:, 0].mean()),
                    extra_train_min=int(usable[:, 1:].min()) if groups > 1 else 0,
                    extra_train_max=int(usable[:, 1:].max()) if groups > 1 else 0,
                    extra_train_mean=float(volume),
                    train_mean_per_bank=float(usable.mean()),
                    objectives_per_bank=2 if groups > 1 else 1,
                    starts_per_objective=3,
                    base_forecasts=36 if groups > 1 else 3,
                    actual_protein_overlap=2767 if who == 'Komet' and phase == 'validation' else 0,
                )
            )
    assert len(refs) == 61
    return refs, panels


def compile_tables(pin):
    raw, z = L.restore(pin)
    pack = h.load()
    folder = L.fit.ROOT
    exposures, panels = policy(pack, z, raw)
    metrics, cross, work, validation, locked = [
        table(folder, q) for q in ('metrics', 'crossover', 'workload', 'calibration', 'matched')
    ]
    summary = []
    for k in EXPECTED:
        row = filtered(metrics, method=k)[0]
        at = filtered(work, method=k, policy='fixed_Komet')[0]
        validate = filtered(validation, method=k, data='validation')[0]
        costs = filtered(locked, method=k)[0]
        assert float(row['cutoff']) == float(validate['cutoff'])
        assert float(row['cutoff']) == L.old.L.f5.threshold(D.validation(), z['scores'][:V, raw['methods'].index(k)])
        assert int(float(row['predicted'])) == int(z['decisions'][:, 0, raw['methods'].index(k)].sum())
        identity = dict(
            method=k,
            role=DESIGN[k],
            direction='Komet' if k == 'Komet' else 'B' if k.startswith('H_') else k[0],
            n=5340,
            reports=2578,
            sampled=2762,
            connectivities=2882,
            proteins=436,
            validation=2768,
            validation_reports=1382,
            validation_MCC=validate['mcc'],
            cutoff=row['cutoff'],
        )
        row0 = {
            a: row[a]
            for a in [
                'predicted',
                'tp',
                'fp',
                'fn',
                'precision',
                'recall',
                'mcc',
                'auc',
                'ap',
                'drug_macro',
                'protein_macro',
            ]
        }
        calibration = 27 if '_both_' in k else (3 if '_r0s0_' in k else 0)
        incoming = dict(
            calls_add='0', calls_remove='0', reports_add='0', reports_remove='0', sampled_add='0', sampled_remove='0'
        )
        if k != 'Komet':
            match = filtered(cross, method=k, reference='Komet', policy='mcc')[0]
            incoming = dict(
                zip(
                    incoming,
                    [
                        match[x]
                        for x in ('added', 'removed', 'reports_in', 'reports_out', 'nonreports_in', 'nonreports_out')
                    ],
                )
            )
        summary.append(
            dict(
                **identity,
                **row0,
                **incoming,
                at_1629=at['tp'],
                calls_to_1540=costs['first_calls'],
                base_banks=1 if k == 'Komet' else 6,
                base_models=3 if k == 'Komet' else 36,
                calibration_models=calibration,
                per_calibration_fit=2560 if calibration else 0,
            )
        )
    comparisons = []
    for group in ('uncertainty', 'pairs', 'fixed_work', 'equal_reports'):
        allrows = table(folder, group)
        for row in allrows:
            if row['method'] not in EXPECTED or row['reference'] != 'Komet':
                continue
            if group == 'uncertainty' and row['policy'] not in ('fixed_MCC', 'reestimated_MCC'):
                continue
            if group == 'pairs' and (
                row['cohort'] != 'overall' or row['metric'] not in ('mcc', 'auc', 'ap', 'drug_macro', 'protein_macro')
            ):
                continue
            if group == 'fixed_work' and row['calls'] != '1629':
                continue
            title = dict(
                uncertainty=row.get('policy', 'threshold'),
                pairs='fixed_MCC',
                fixed_work='fixed_1629',
                equal_reports='first_1540',
            )[group]
            inference = 'paired_influence' if group == 'pairs' else 'paired_product_bootstrap'
            comparisons.append(
                dict(
                    method=row['method'],
                    reference='Komet',
                    policy=title,
                    metric=row['metric'],
                    n=5340,
                    connectivities=2882,
                    proteins=436,
                    mixed=row.get('mixed_groups', '0'),
                    **{k: row[k] for k in ('observed', 'baseline', 'difference', 'low', 'high')},
                    uncertainty=inference,
                    draws=row.get('draws', '0'),
                    fraction_both=row.get('fraction_both', 'not_applicable'),
                )
            )
    return dict(summary=summary, paired=comparisons, volume=exposures, opportunities=panels)


def write(pin):
    target = L.fit.ROOT / 'register'
    rows = compile_tables(pin)
    assert not target.exists()
    target.mkdir()
    files = {}
    for key, vals in rows.items():
        p = target / (key + '.tsv')
        D.save_rows(p, vals)
        files[p.name] = dict(rows=len(vals), sha256=cfg.sha(p))
    cfg.save(
        target / 'manifest.json', dict(seal=pin, files=files, source=cfg.sha(Path(__file__)), development_only=True)
    )
    print(
        'Verified 61 source volumes and 6 recipient exposure distributions',
        len(rows['paired']),
        cfg.sha(target / 'manifest.json'),
    )


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--seal', required=True)
    with L.threadpool_limits(1):
        write(p.parse_args().seal)
