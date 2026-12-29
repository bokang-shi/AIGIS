"""Small controls without private data. Also verify a complete protected grade directory."""

import argparse
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import numpy as np
import pandas as pd

for name in ('XIX', 'XX', 'XXII'):
    os.environ.setdefault(name, str(Path(__file__).parent / 'unused'))
import paths_h1 as p
import history_h1 as h
import transfer_h1 as t
import assess_h1 as a


def synthetic():
    d = np.array([8, 8, 8, 8, 11, 11])
    targets = np.array([1, 2, 1, 2, 1, 2])
    weak = np.array([False, True, False, False, False, True])
    groups = np.array([0, 0, 1, 1, 2, 2])
    source, pairs, outcome = h.directed(d, targets, weak, groups, False)
    checked = pairs == h.L + 2
    assert checked.sum() == 3 and outcome[checked].sum() == 2
    # There are two directed edges for the all-active panel, one for each possible anchor.
    assert len(pairs) == 4 and np.count_nonzero(pairs == 2 * h.L + 1) == 1
    axis, tot, amount = h.aggregate(source, pairs, outcome, True)
    assert tot[axis == h.L + 2].item() == 2 and amount[axis == h.L + 2].item() == 1.5
    axis, tot, amount = h.aggregate(source, pairs, outcome, False)
    assert tot[axis == h.L + 2].item() == 3 and amount[axis == h.L + 2].item() == 2
    s = np.array([[0, 1]] * 5)
    c = np.array([[0, 2], [0, 2], [0, 2], [0, 2], [2, 1]])
    ids = np.array([[0, 1, 2]] * 5)
    field = np.ones((5, 3, 4))
    field[1, 2, 3] = 0.5
    field[2, 1, 0] = np.nan
    field[3, 2, 2] = np.nan
    mapper = np.array([0, p.PROTEINS, 2])
    assert t.majority(ids, field, mapper, s, c).tolist() == [True, False, False, False, False]
    before = np.array([[0, 1], [0, 1]])
    after = np.array([[0, 2], [0, 3]])
    m = np.array([0.2, 0.44, 0.1, 0.6])
    bank = SimpleNamespace(
        axis=np.array([h.L * h.L]), size=np.zeros(1), fail=np.zeros(1), centre=0.25, total=np.full(len(m), 10), mean=m
    )
    choices = h.choices({'report': bank, 'paper': bank}, np.arange(4), before, after, np.ones(2, bool))
    assert choices['report_slack'].tolist() == [True, False] and choices['paper_bound'].tolist() == [True, False]
    np.testing.assert_array_equal(t.use(choices['report_slack'], before, after), [[0, 2], [0, 1]])
    v, uncertainty, direct, _ = h.lookup(bank, np.array([[0]]), np.array([[1]]))
    assert v.item() == 0.44 and direct.item() == 0 and uncertainty.item() > 0
    doc = a.split(np.array([0, 0, 1, 1]))
    sc = a.split(np.array([0, 1, 2, 3]))
    cx = np.array([1.0, 0.0, 0.0, 0.0])
    cy = np.array([1.0, 1.0, 1.0, 0.0])
    score, doc_delta, sc_delta = a.compare(cx, cy, dict(metric='weak_returned'), doc, sc)
    assert score['advantage'] == 0.5 and score['direction'] == 'win'
    np.testing.assert_allclose(doc_delta, [0.5, 0.5])
    np.testing.assert_allclose(sc_delta, [2 / 3, 1 / 3, 1 / 3, 2 / 3])
    with tempfile.TemporaryDirectory() as temp:
        f = Path(temp) / 'filters.npz'
        np.savez(f, drop=np.zeros(639648, dtype=bool))
        try:
            t.control(f.parent)
        except AssertionError:
            pass
        else:
            raise ValueError('An altered training mask was accepted')
    print('Passed synthetic controls')


def certify(root):
    checks = json.loads((p.HERE / 'manifest.json').read_bytes())
    for file, digest in checks['code'].items():
        p.pin(p.HERE / file, digest)
    for file, data in checks['grades'].items():
        p.pin(root / file, data['sha256'])
        assert len(pd.read_table(root / file)) == data['rows']
    table = pd.read_table(root / 'tally.tsv')
    for method in (a.PRIMARY, a.SENS):
        line = table[(table.subset == 'screened') & (table.method == method) & (table.against == 'all')]
        assert len(line) == 1 and line.wins.item() == 55
    g = pd.read_table(root / 'comparisons.tsv')
    row = g[
        (g.subset == 'screened')
        & (g.method == a.PRIMARY)
        & (g.endpoint == 'Kd')
        & (g.metric == 'weak_returned')
        & (g.reference == 'ppb3_max')
    ]
    assert len(row) == 1 and row.numerator.item() == 34 and row.base_numerator.item() == 35
    print('Passed all aggregate digests and historical anchor checks')


if __name__ == '__main__':
    args = argparse.ArgumentParser()
    args.add_argument('--grades', type=Path)
    options = args.parse_args()
    synthetic()
    if options.grades is not None:
        certify(options.grades)
