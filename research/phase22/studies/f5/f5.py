"""Restore and verify the Phase XXII F5 held-protein development interventions."""

import argparse
import json
import os
import sys
from importlib.metadata import version
from pathlib import Path

for key in (
    'MKL_NUM_THREADS',
    'OPENBLAS_NUM_THREADS',
    'NUMEXPR_NUM_THREADS',
    'BLIS_NUM_THREADS',
    'VECLIB_MAXIMUM_THREADS',
):
    os.environ[key] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['OMP_NUM_THREADS'] = '3'

import numpy as np

from f5_data import (
    BUDGET,
    HERE,
    MATERIALS,
    SEEDS,
    TE,
    TR,
    VA,
    array_digest,
    digest,
    log,
    packet,
    require,
    save_json,
    source_digests,
    validation,
    verify_inputs,
)


def threshold(y, p):
    """Highest validation cutoff attaining the largest MCC, keeping entire tie blocks."""
    order = np.argsort(-p, kind='stable')
    end = np.r_[np.diff(p[order]) != 0, True]
    tp = np.cumsum(y[order], dtype=float)[end]
    calls = np.flatnonzero(end) + 1.0
    positives = float(y.sum())
    n = len(y)
    mcc = (tp * n - calls * positives) / np.sqrt((calls * (n - calls) * positives * (n - positives)).clip(1.0))
    return float(p[order][end][mcc.argmax()])


def policy(scores):
    expected = MATERIALS['score_array_sha256']
    require(set(scores) == set(expected), 'method roster mismatch')
    y = validation()
    require(len(y) == VA and set(np.unique(y)) == {0.0, 1.0}, 'invalid validation outcomes')
    hashes = {}
    cutoffs = {}
    for name, vector in scores.items():
        require(
            vector.shape == (VA + TE,) and vector.dtype == np.dtype('<f8') and np.isfinite(vector).all(),
            'invalid score vector ' + name,
        )
        hashes[name] = array_digest(vector)
        cutoffs[name] = threshold(y, vector[:VA])
    require(abs(cutoffs['Komet'] - (-0.01431711483746767)) < 1.0e-14, 'Komet validation cutoff drift')
    require(np.sum(scores['Komet'][VA:] >= cutoffs['Komet']) == BUDGET, 'Komet workload drift')
    return dict(
        validation_mcc_cutoffs=cutoffs,
        score_array_sha256=hashes,
        original_array_matches={key: tag == expected[key] for key, tag in hashes.items()},
        fixed_calls=BUDGET,
    )


def prepare(out):
    require('F5_REVIEW' not in os.environ, 'unset F5_REVIEW before fitting')
    source = source_digests()
    inputs = verify_inputs()
    out.mkdir(exist_ok=False, parents=True)
    from f5_models import fit

    scores, fits, banks = fit(out)
    rules = policy(scores)
    with (out / 'scores.npz').open('xb') as stream:
        np.savez(stream, **scores)
    require(source == source_digests(), 'source changed during fit')
    record = dict(
        review_access=False,
        source=source,
        inputs=inputs,
        train=TR,
        validation=VA,
        application=TE,
        seeds=list(SEEDS),
        fitted_trees=300,
        reported_trees=180,
        models=fits,
        fields=banks,
        scores_sha256=digest(out / 'scores.npz'),
        policy=rules,
        versions={k: version(k) for k in ('numpy', 'scipy', 'lightgbm', 'pandas', 'scikit-learn', 'threadpoolctl')},
        python=sys.version.split()[0],
    )
    save_json(out / 'seal.json', record)
    log('Original model texts', sum(s['same_model_text'] for s in fits.values()), 'of', len(fits))
    log('Original margins', sum(s['same_margin_array'] for s in fits.values()), 'of', len(fits))
    log('Original score arrays', sum(rules['original_array_matches'].values()), 'of', len(scores))
    log('Seal SHA-256', digest(out / 'seal.json'))


def check_exact(record):
    """Require bitwise agreement with the original Windows replay before grading."""
    require(record['policy']['score_array_sha256'] == MATERIALS['score_array_sha256'], 'score array drift')
    require(set(record['fields']) == set(MATERIALS['optional']['cache']), 'missing evidence matrix')
    for name, fields in record['fields'].items():
        require(fields['sha256'] == MATERIALS['optional']['cache'][name]['fields_sha256'], 'field drift ' + name)
    for key, card in record['models'].items():
        pin = MATERIALS['original_fits'][key]
        for field, value in pin.items():
            require(card[field] == value, 'model or raw margin drift ' + key + ' ' + field)


def restore(out, seal, exact=False):
    """Verify all inputs, models and policy before importing the reviewed-outcome reader."""
    path = out / 'seal.json'
    require(digest(path) == seal, 'recorded SHA-256 does not match seal')
    record = json.loads(path.read_bytes())
    require(record['review_access'] is False and record['source'] == source_digests(), 'changed source or missing lock')
    require(record['inputs'] == verify_inputs(), 'bound input set changed')
    require(set(record['models']) == set(MATERIALS['original_fits']), 'model roster mismatch')
    for key, card in record['models'].items():
        require(digest(out / 'weights' / (key + '.txt')) == card['model_sha256'], 'stored model digest drift ' + key)
    target = out / 'scores.npz'
    require(record['scores_sha256'] == digest(target), 'score file digest drift')
    with np.load(target, allow_pickle=False) as archive:
        scores = {name: archive[name] for name in archive.files}
    rules = policy(scores)
    require(record['policy'] == rules, 'validation threshold or workload mismatch')
    if exact:
        check_exact(record)
    return scores, rules['validation_mcc_cutoffs']


def main():
    if not __debug__ or sys.version_info < (3, 11):
        raise RuntimeError('Use Python 3.11+ with assertions enabled')
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('audit-inputs', help='Check all pre-review bindings and split invariants')
    train = sub.add_parser('fit', help='Train matched learners and lock scores before outcome access')
    train.add_argument('--output', type=Path, required=True)
    grade = sub.add_parser('evaluate', help='Read only the approved, already reviewed development labels')
    grade.add_argument('--output', type=Path, required=True)
    grade.add_argument('--seal', help='SHA-256 printed at fit completion', required=True)
    grade.add_argument('--bootstrap', action='store_true', help='Rebuild paired fixed-work product intervals')
    grade.add_argument('--compare', action='store_true', help='Require agreement with the published aggregate subset')
    grade.add_argument(
        '--require-exact', action='store_true', help='Require original field, model, margin and score digests'
    )
    args = parser.parse_args()
    if args.command == 'audit-inputs':
        files = verify_inputs()
        packet()
        log('Checked', len(files), 'files. Split sizes:', TR, VA, TE)
        return
    output = args.output.resolve()
    require(not output.is_relative_to(HERE), 'choose a private output directory outside this source tree')
    if args.command == 'fit':
        prepare(output)
    else:
        scores, cuts = restore(output, args.seal, args.require_exact)
        from f5_review import evaluate

        result = evaluate(output / 'review', scores, cuts, args.seal, args.bootstrap, args.compare)
        log(
            'Reviewed',
            result['rows'],
            'pairs. Reference records checked',
            sum(result['aggregate_rows_compared'].values()),
        )
        log('Review receipt SHA-256', digest(output / 'review/receipt.json'))


if __name__ == '__main__':
    main()
