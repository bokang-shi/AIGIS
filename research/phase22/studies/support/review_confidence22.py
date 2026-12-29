"""Full-roster validation-MCC scoring for the legal biological-discount contrasts."""

import argparse
import locks_confidence22 as L
import review_support22 as shared
import review_locked22 as evaluate

DIRECT = ('reciprocal_nearest', 'original_nearest', 'neural_nearest', 'tree_nearest')
SENS = ('reciprocal_eight', 'reciprocal_odds', 'reciprocal_reassigned')
PAIRS = [
    *[
        (m, 'Komet')
        for m in (*DIRECT, *SENS, 'H_B_cautious', 'H_A_cautious', 'network_mean', 'A_support', 'combined_lower')
    ],
    *[(m, L.BASE[m.split('_')[0]]) for m in (*DIRECT, *SENS)],
    *[(L.CHOICE, m) for m in (*SENS, L.PLUS)],
    *[(m, m.split('_')[0] + '_reassigned') for m in DIRECT[1:]],
]


def title(k):
    if k in (*L.PRIOR, 'network_mean', 'combined_lower'):
        return shared.title(k)
    if k == 'H_A_cautious':
        return 'historical'
    if k == L.CHOICE:
        return 'primary'
    if k == L.PLUS:
        return 'reciprocal_check'
    if k in DIRECT:
        return 'cross_model'
    if k.endswith('reassigned'):
        return 'pseudo_receptor'
    return 'sensitivity'


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--seal', required=True)
    p.add_argument('--bootstrap', action='store_true')
    args = p.parse_args()
    with L.threadpool_limits(1):
        evaluate.review(
            args.seal, args.bootstrap, L, PAIRS, title, 'receptor_confidence', 'review_confidence22.py', models=0
        )
