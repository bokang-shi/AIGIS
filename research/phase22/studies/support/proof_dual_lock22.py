"""Verify three-, six-, twelve-model readouts and equal calibration references without application outcomes."""

import os
import numpy as np
import review_density22 as R

L = R.L


def main():
    assert 'F5_REVIEW' not in os.environ
    keep, old, z = L.legal.earlier()
    raw = L.cfg.packet(L.r.INPUT)
    x = np.random.default_rng(862).normal(size=z.shape) * 3 - 1
    pred = L.logits(x, z)
    lo = x.mean(1) - x.std(1)
    saved = z.mean(1) - z.std(1)
    np.testing.assert_allclose(pred[L.CHOICE], lo.min(0))
    np.testing.assert_allclose(pred[L.PLUS], np.minimum(lo[1], saved[1]))
    np.testing.assert_allclose(pred[L.BOTH], 0.5 * (lo.min(0) + saved.min(0)))
    calibration, rows = L.calibrated(pred, raw)
    print('Fixed calibration folds', len(rows), sum(r['applied'] for r in rows), min(r['min_proteins'] for r in rows))
    signals = {**{k: L.expit(v) for k, v in pred.items()}, **calibration}
    policy, scores, values = L.legal.decisions(keep, old, signals)
    roster = {k for p in R.PAIRS for k in p}
    assert roster.issubset(scores) and len(scores) == 34
    assert set(R.title(k) for k in scores if k not in keep) == {
        'objective_three',
        'primary_six',
        'transfer_six',
        'complement_twelve',
        'training_calibration',
        'control_three',
        'control_six',
        'control_twelve',
    }
    template = dict(methods=list(scores), policies=policy)
    t = raw.t[-L.TE :]
    d = raw.g[-L.TE :]
    y = (np.random.default_rng(1357).permutation(L.TE) < R.shared.TOTAL).astype('d')
    crossover = R.shared.crossover(template, values, y, R.PAIRS)
    assert len(crossover) == len(R.PAIRS) * 3
    blocks = R.shared.S.BLOCK
    pairs = R.shared.match_tables(template, values, y, d, t, R.PAIRS, draws=blocks)
    assert len(pairs) == len(R.PAIRS) * 3
    print('Synthetic writes and control readouts passed', len(scores), 'score vectors', len(R.PAIRS), 'paired cells')


if __name__ == '__main__':
    with L.threadpool_limits(1):
        main()
