"""Grade the frozen validation choices, paired alternatives and their within-study envelope."""

import argparse
from pathlib import Path
import consensus_core22 as s
import graph_inspect22 as g


def comparisons(card):
    methods = [k['method'] for k in card['validation'] if not k['method'].endswith('_anchor')]
    assert len(methods) == 32 and len(set(methods)) == 32
    family = [(name, 'Komet') for name in methods]
    pairs = [*family, *[(k, k[0:2] + 'anchor') for k in methods], ('A_anchor', 'Komet'), ('B_anchor', 'Komet')]
    return pairs, family


def run(pin, mode):
    card, arr = s.check(pin)
    pairs, family = comparisons(card)
    y = g.checked_labels()
    if mode == 'public':
        tables = g.levels(card['names'], card['budgets'], arr, y)
        tables['validation'] = card['validation']
        measurements = {r['method']: r for r in tables['summary']}
        tables['selected'] = [dict(rule=k, **measurements[v]) for k, v in card['selected'].items()]
    else:
        tables = g.inference(card['names'], arr, pairs, y, family)
    g.write_tables(
        s.ROOT / mode,
        tables,
        dict(kind='validation_pooling', decision=pin, program=s.c.digest(Path(__file__)), selection=card['selected']),
    )


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['public', 'intervals'])
    ap.add_argument('--seal', required=True)
    args = ap.parse_args()
    run(args.seal, args.mode)
