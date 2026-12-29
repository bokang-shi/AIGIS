"""Grade the six-opportunity low-rank contrast with the same sealed development protocol."""

import argparse
import locks_density22 as L
import review_support22 as shared

KEYS = ('direct_mean', 'density_mean', L.CHOICE, L.PLUS, L.BOTH)
PAIRS = [
    L.CONTRAST,
    ('density_lower', 'direct_lower'),
    *[(m, 'Komet') for m in KEYS],
    *[(m, k) for m in (L.CHOICE, L.PLUS, L.BOTH) for k in ('A_support', 'large_lower', 'H_B_cautious')],
    (L.PLUS, L.CHOICE),
    (L.BOTH, L.PLUS),
    ('transfer_mean', 'large_mean'),
    *[(m + '_guard', m) for m in KEYS],
    *[(m + '_guard', 'Komet') for m in KEYS],
]


def title(k):
    if k in L.PRIOR:
        return shared.title(k)
    if k in L.CONTRAST:
        return 'objective_three'
    if k == L.CHOICE:
        return 'primary_six'
    if k == L.PLUS:
        return 'transfer_six'
    if k == L.BOTH:
        return 'complement_twelve'
    if k.endswith(('_guard', '_cal')):
        return 'training_calibration'
    if k.startswith(('direct', 'density')):
        return 'control_three'
    if k.startswith('complete'):
        return 'control_twelve'
    return 'control_six'


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--seal', required=True)
    p.add_argument('--bootstrap', action='store_true')
    args = p.parse_args()
    with L.threadpool_limits(1):
        shared.review(args.seal, args.bootstrap, L, PAIRS, title, 'positive_density', 'review_density22.py')
