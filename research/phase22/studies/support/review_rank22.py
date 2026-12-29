"""Grade the nested early-recovery rankers with the sealed F5 development protocol."""

import argparse
import locks_rank22 as L
import review_support22 as shared
import review_locked22 as evaluate

KEYS = ('base_consensus', 'binary_consensus', 'global_consensus', 'broad_consensus', L.CHOICE, L.PLUS, L.BOTH)
PAIRS = [
    *[(m, 'Komet') for m in KEYS],
    *[
        (m, base)
        for m in (L.CHOICE, L.BOTH)
        for base in ('base_consensus', 'binary_consensus', 'global_consensus', 'A_support', 'large_lower')
    ],
    (L.PLUS, 'base_single'),
    (L.PLUS, 'binary_single'),
    (L.PLUS, 'global_single'),
    (L.CHOICE, L.PLUS),
    (L.CHOICE, 'broad_consensus'),
    (L.BOTH, L.CHOICE),
    ('early_guard', 'Komet'),
    ('early_guard', L.CHOICE),
]


def title(k):
    if k in L.PRIOR:
        return shared.title(k)
    if k == L.CHOICE:
        return 'primary_consensus'
    if k == L.PLUS:
        return 'primary_single'
    if k == L.BOTH:
        return 'conditional_consensus'
    if k.startswith('base_'):
        return 'frozen_source'
    if k.endswith('_guard'):
        return 'penalty_sensitivity'
    if k.endswith('_single'):
        return 'single_control'
    return 'consensus_control'


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--seal', required=True)
    p.add_argument('--bootstrap', action='store_true')
    args = p.parse_args()
    with L.threadpool_limits(1):
        evaluate.review(args.seal, args.bootstrap, L, PAIRS, title, 'nested_early_recovery', 'review_rank22.py')
