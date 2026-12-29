"""Measure score and rank drift without loading validation or development outcomes."""

import argparse
from pathlib import Path
import numpy as np
import os
from scipy.stats import spearmanr
import margins_km22 as m

c, D = m.c, m.D
TRAIN, VALID, ASSESS = c.TRAIN, c.VALID, c.ASSESS
ROOT = m.ROOT
STAGES = ('cpu', 'gpu', 'matched', 'whole')


def compare_pair(pair, method, baseline, bank, rows, first, second):
    assert first.shape == second.shape == rows.shape
    assert np.isfinite(first).all() and np.isfinite(second).all()
    assert np.all(np.diff(rows) > 0)
    panel = {
        'all_issued': np.ones(len(rows), bool),
        'validation': (rows >= TRAIN) & (rows < TRAIN + VALID),
        'development': rows >= TRAIN + VALID,
    }
    out = []
    for name, use in panel.items():
        a, b = first[use].astype('d'), second[use].astype('d')
        error = a - b
        linear = np.corrcoef(a, b)[0, 1]
        ordinal = spearmanr(a, b).statistic
        assert len(a) > 10 and np.isfinite(linear) and np.isfinite(ordinal)
        item = dict(
            comparison=pair,
            method=method,
            reference=baseline,
            bank=bank,
            scope=name,
            n=int(use.sum()),
            identical=int((a == b).sum()),
            mean_absolute=np.abs(error).mean(),
            max_absolute=np.abs(error).max(),
            rms=np.sqrt(np.mean(np.square(error))),
            pearson=linear,
            spearman=ordinal,
            sign_changes=int(np.sum((a > 0) != (b > 0))),
            sign_change_rate=np.mean((a > 0) != (b > 0)),
        )
        out.append(item)
    return out


def probe(tables):
    receipt = c.read(ROOT / 'cpu/cpu.json')
    packet = ROOT / 'cpu/cpu.npz'
    info = receipt['source']
    assert receipt['output'] == c.digest(packet) and info['method']['authors'] == c.METHOD
    assert not info['method']['validation_outcomes'] and not info['method']['assessment_outcomes']
    assert info['seed'] == c.STARTS[0] and info['source'] == c.role(tables, 'F')[2]
    assert info['threads'] == 20 and receipt['first'] >= receipt['last'] > 0
    with np.load(packet, allow_pickle=False) as z:
        np.testing.assert_array_equal(z['rows'], np.arange(TRAIN, c.SIZE))
        score = z['values']
    assert c.vector(score) == receipt['digest']
    return score


def run(stage, save):
    assert __debug__ and 'F5_REVIEW' not in os.environ
    inputs = m.earlier(m.control.h.load())
    q = np.arange(TRAIN, c.SIZE)
    with np.load(D.check('core', 'komet/protein_frozen.npz'), allow_pickle=False) as z:
        assert tuple(z['seed']) == c.STARTS and int(z['expo']) == c.EXPONENT
        older = z['score']
    rows = []
    for i, a in enumerate(c.STARTS):
        for j, b in enumerate(c.STARTS):
            if i <= j:
                continue
            rows.extend(compare_pair('historical_start_difference', str(a), str(b), 'F', q, older[i], older[j]))
    cpu = probe(inputs)
    rows.extend(compare_pair('device_probe', 'cpu_7931', 'historical_7931', 'F', q, cpu, older[0]))
    origin = dict(history=c.digest(D.check('core', 'komet/protein_frozen.npz')), probe=c.digest(ROOT / 'cpu/cpu.json'))
    cards = {}
    if stage in ('gpu', 'whole', 'matched'):
        sides = {'whole': ('cpu_matched', 'gpu_pilot'), 'matched': ('cpu_matched',), 'gpu': ('gpu_pilot',)}[stage]
        for key in sides:
            folder = ROOT / ('pilot' if key == 'cpu_matched' else 'pilotGPU')
            data, summary = m.verify(folder, inputs, True)
            cards[key] = data
            origin[key] = summary['product']
            full = data['F'][1][0]
            rows.extend(compare_pair('runtime_probe', key, 'historical_7931', 'F', q, full, older[0]))
            rows.extend(compare_pair('runtime_probe', key, 'cpu_7931', 'F', q, full, cpu))
    if stage == 'whole':
        for bank in c.NUCLEUS:
            left, right = cards['cpu_matched'][bank], cards['gpu_pilot'][bank]
            np.testing.assert_array_equal(left[0], right[0])
            rows.extend(
                compare_pair('matched_hardware', 'cpu_matched', 'gpu_pilot', bank, left[0], left[1][0], right[1][0])
            )
    if stage in ('whole', 'matched'):
        full, report = m.verify(ROOT / 'completed', inputs)
        origin['completed'] = report['product']
        m.load(m.control.h.load())
        for i, key in enumerate(c.STARTS):
            rows.extend(
                compare_pair(
                    'fresh_full', 'fresh_' + str(key), 'historical_' + str(key), 'F', q, full['F'][1][i], older[i]
                )
            )
        rows.extend(
            compare_pair('fresh_full', 'fresh_mean', 'historical_mean', 'F', q, full['F'][1].mean(0), older.mean(0))
        )
    for item in rows:
        if item['scope'] == 'all_issued':
            print(
                item['method'],
                item['reference'],
                item['bank'],
                item['n'],
                item['identical'],
                *(round(float(item[k]), 6) for k in ('mean_absolute', 'spearman', 'pearson', 'sign_change_rate')),
            )
    if save:
        target = ROOT / ('portability_' + stage)
        target.mkdir(exist_ok=False)
        table = target / 'drift.tsv'
        D.save_rows(table, rows)
        c.save(
            target / 'manifest.json',
            dict(
                stage=stage,
                labels=False,
                development_only=True,
                source=c.digest(Path(__file__)),
                inputs=origin,
                files={table.name: dict(rows=len(rows), sha256=c.digest(table))},
            ),
        )
        print('Checked', len(rows), c.digest(table))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=STAGES)
    p.add_argument('--save', action='store_true')
    opts = p.parse_args()
    with m.control.train.threadpool_limits(1):
        run(opts.stage, opts.save)
