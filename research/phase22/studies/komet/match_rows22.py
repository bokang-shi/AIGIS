"""Cross-check each Komet training and receiving index against the historical AIGIS archive."""

from argparse import ArgumentParser
from pathlib import Path
import os
import csv
import collections
import numpy as np
import margins_km22 as link

cfg, prior = link.c, link.control
HISTORICAL = '47041d38ca04a8b74e21046d99d781bdac400f795ddfcb9b6771b27a650f4807'
TR, V, N = cfg.TRAIN, cfg.VALID, cfg.ASSESS


def examine(path, completed):
    assert 'F5_REVIEW' not in os.environ and __debug__ and cfg.digest(path) == HISTORICAL
    with path.open('r', encoding='utf8', newline='') as file:
        official = list(csv.DictReader(file, delimiter='\t'))
    assert len(official) == 61
    historical = official.pop()
    assert historical['direction'] == 'Komet' and historical['outer'] == 'all'
    ref = prior.h.load()
    inputs = link.earlier(ref)
    role = cfg.issuance(inputs)
    t = inputs['protein']
    full = role['F']
    assert full['training_sha256'] == historical['ordered_training_sha256']
    for key, field in [
        ('training', 'training'),
        ('proteins', 'proteins'),
        ('ligands', 'ligands'),
        ('positives', 'reports'),
        ('validation', 'validation'),
        ('assessment', 'assessment'),
    ]:
        assert full[key] == int(historical[field])
    assert np.isin(t[TR : TR + V], t[:TR]).sum() == int(historical['validation_exact_protein']) == 2767
    assert np.isin(t[TR + V :], t[:TR]).sum() == int(historical['assessment_exact_protein']) == 0
    raw, groups, files = prior.h.originals(t)
    assert len(files) == 70
    for side in ('A', 'B'):
        np.testing.assert_array_equal(raw[side], ref[side + '_margins'])
        np.testing.assert_array_equal(groups[side], inputs[side])
    if completed:
        plan = cfg.read(link.ROOT / 'completed/design.json')
        assert role == plan['roles']
        pack, anchors = link.load(ref)
        assert all(pack[side].shape == (6, 3, cfg.SIZE) for side in ('A', 'B'))
        assert all(len(anchors[k]) == 64 for k in ('payload', 'pilot', 'design', 'card', 'script'))
    total = collections.Counter()
    rows = []
    for record in official:
        a = record['direction']
        index = int(record['outer'])
        inner = record['inner']
        bank = a + str(index)
        if inner != 'outer_only':
            bank = bank + 'B' + inner if a == 'A' else 'A' + inner + bank
        total[bank] += 1
        fit, receivers, item = cfg.role(inputs, bank)
        assert role[bank] == item
        assert item['training_sha256'] == record['ordered_training_sha256']
        for attr, source in [
            ('training', 'training'),
            ('proteins', 'proteins'),
            ('ligands', 'ligands'),
            ('positives', 'reports'),
        ]:
            assert item[attr] == int(record[source])
        assigned = receivers[inputs[a][t[receivers]] == index]
        np.testing.assert_array_equal(assigned, np.flatnonzero(groups[a][t] == index))
        assert not np.intersect1d(t[fit], t[assigned]).size
        assert np.count_nonzero((assigned >= TR) & (assigned < TR + V)) == int(record['validation'])
        assert np.count_nonzero(assigned >= TR + V) == int(record['assessment'])
        assert not int(record['validation_exact_protein']) and not int(record['assessment_exact_protein'])
        rows.append(
            dict(
                direction=a,
                bank=bank,
                outer=index,
                inner=inner,
                training=len(fit),
                reports=item['positives'],
                proteins=item['proteins'],
                molecular_landmark_pool=item['ligands'],
                validation=int(record['validation']),
                development=int(record['assessment']),
                receptor_overlap=0,
                matched_training_indices=True,
                same_received_indices=True,
                ordered_training_sha256=item['training_sha256'],
                assigned_sha256=cfg.vector(assigned),
                distinct_starts=3,
                aigis_objectives=2,
                komet_objectives=1,
            )
        )
    assert len(total) == 35 and sum(total.values()) == 60
    assert all(n == (1 if len(k) == 2 else 2) for k, n in total.items())
    assert sum(x['validation'] for x in rows) == 2 * 6 * V
    assert sum(x['development'] for x in rows) == 2 * 6 * N
    print('All 60 directed comparisons match on ordering and training rows across 35 distinct reference sets.')
    if completed:
        out = link.ROOT / 'checks'
        out.mkdir(exist_ok=False)
        table = out / 'assignment.tsv'
        prior.D.save_rows(table, rows)
        cfg.save(
            out / 'manifest.json',
            dict(
                files={table.name: dict(rows=len(rows), sha256=cfg.digest(table))},
                predecessors=HISTORICAL,
                inputs=cfg.SIGNATURE,
                prior=cfg.MATERIAL,
                design=anchors['design'],
                models=anchors['card'],
                draws=0,
                development_only=True,
                source=cfg.digest(Path(__file__)),
            ),
        )
        print('Archive and issued Komet forecasts verified', cfg.digest(table))


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--completed', action='store_true')
    parser.add_argument(
        '--historical', type=Path, default=cfg.HERE.parents[1] / 'evidence/f5_receptor/support/guardRepeatA/volume.tsv'
    )
    args = parser.parse_args()
    with prior.train.threadpool_limits(1):
        examine(args.historical, args.completed)
