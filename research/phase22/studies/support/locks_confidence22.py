"""Lock biological transfer discounts for every receiving row under its legal reference bank."""

import hashlib
import os
import numpy as np
from threadpoolctl import threadpool_limits

import locks_support22 as first

cfg, D, old = first.cfg, first.D, first.old
TR, VA, TE = cfg.TR, cfg.VA, cfg.TE
SOURCE = cfg.sha(first.FOLDER/'lock.json')
CHOICE = 'reciprocal_nearest'
PLUS = 'original_nearest'
PRIOR = first.PRIOR
NAMES = ('reciprocal', 'original', 'neural', 'tree')
BASE = {'reciprocal': 'H_B_cautious', 'original': 'H_A_cautious', 'neural': 'network_mean', 'tree': 'large_lower'}
SCALE = 0.15
PSEUDO = 918271


class r:
    local = first.r.local
    REPORT = local.results('confidenceA')
    MARGINS = first.r.ROOT / 'models.npz'


FOLDER = r.REPORT / 'locked'


def code():
    names = ['CONFIDENCE.md', 'locks_confidence22.py']
    return dict(
        local={k: cfg.sha(cfg.HERE / k) for k in names},
        previous=SOURCE,
        base=first.code(),
        history=old.L.OLD['H'],
        input=D.PINNED['core']['protein.npz']['sha256'],
    )


def assign(sequence, seed):
    values = [
        int.from_bytes(hashlib.sha256((str(seed) + '|' + str(s)).encode()).digest()[:8], 'little') for s in sequence
    ]
    return np.array(values, dtype='u8')


def bank(arm, groups, t, P, priority):
    present = np.unique(t[:TR])
    n = int(groups.max()) + 1
    assert n in (5, 25)
    supports = np.full((3, len(P)), np.nan)
    indices = np.full(len(P), -1, 'i4')
    logs = []
    for b in range(n):
        legal = present[groups[present] != b]
        receiving = np.flatnonzero(groups == b)
        assert len(legal) > 8 and not np.intersect1d(legal, receiving).size
        values = P[np.ix_(receiving, legal)].astype('d')
        strongest = np.partition(values, -8, axis=1)[:, -8:]
        supports[0, receiving] = strongest.max(1)
        supports[1, receiving] = np.sqrt((strongest**2).mean(1))
        j = (priority[receiving] % len(legal)).astype('i4')
        pseudo = legal[j]
        indices[receiving] = pseudo
        perturbed = P[np.ix_(pseudo, legal)].astype('d')
        perturbed[np.arange(len(receiving)), j] = 0
        supports[2, receiving] = perturbed.max(1)
        assert not np.isin(pseudo, receiving).any()
        logs.append(
            dict(
                source=arm,
                fold=b,
                legal=len(legal),
                receivers=len(receiving),
                training_pairs=int(np.isin(t[:TR], legal).sum()),
                validation_pairs=int(np.sum(groups[t[TR : TR + VA]] == b)),
                assessment_pairs=int(np.sum(groups[t[-TE:]] == b)),
                eligible_digest=cfg.sig(legal.astype('i4')),
            )
        )
    assert np.isfinite(supports).all() and supports.min() > 0 and supports.max() <= 1 and (indices >= 0).all()
    return supports[:, t[TR:]], logs, indices


def discount(scores, similarity, odds=False):
    confidence = similarity**2 / (similarity**2 + SCALE**2)
    assert np.all((confidence > 0) & (confidence < 1)) and np.all((scores >= 0) & (scores <= 1))
    p = scores * confidence
    if odds:
        p = p / (1 - scores + p)
    assert np.isfinite(p).all() and np.all(p >= 0) and np.all(p <= scores + 1.0e-12)
    return p


def derive(index, past):
    record = cfg.data.binding('cache') / 'decisions/H'
    assert cfg.sha(record / 'lock.json') == old.L.OLD['H']
    card = cfg.load(record / 'lock.json')
    assert cfg.sha(record / 'scores.npz') == card['scores_hash'] and not card['labels_loaded']
    assert card['origins']['allocations'] == [727139, 916391]
    with np.load(record / 'scores.npz', allow_pickle=False) as z:
        source = z['scores']
        names = z['methods'].tolist()
    with np.load(D.check('core', 'protein.npz'), allow_pickle=False) as z:
        sequence = z['seq']
    scores = {k: past['scores'][:, index['methods'].index(k)] for k in (*PRIOR, 'network_mean', 'combined_lower')}
    scores['H_A_cautious'] = source[:, names.index('A_cautious')]
    np.testing.assert_array_equal(scores['H_B_cautious'], source[:, names.index('B_cautious')])
    assert old.L.f5.threshold(D.validation(), scores['H_A_cautious'][:VA]) == card['selectors']['A_cautious']['mcc']
    t = D.packet()[1]
    plans = [(assign(sequence, k) % 5).astype('i4') for k in (916391, 727139)]
    with np.load(first.r.ROOT / 'roles.npz', allow_pickle=False) as z:
        outer = z['outer']
    assert cfg.sig(outer) == cfg.LAYOUT
    plans.extend((outer, outer))
    priority = assign(sequence, PSEUDO)
    P = cfg.prior.kernel()
    audit = []
    observed = {}
    for branch, groups in zip(NAMES, plans, strict=True):
        sim, records, indices = bank(branch, groups, t, P, priority)
        base = scores[BASE[branch]]
        assert np.isfinite(base).all()
        scores[branch + '_nearest'] = discount(base, sim[0])
        scores[branch + '_eight'] = discount(base, sim[1])
        scores[branch + '_odds'] = discount(base, sim[0], True)
        scores[branch + '_reassigned'] = discount(base, sim[2])
        observed[branch] = dict(affinity=cfg.sig(sim), assigned=cfg.sig(groups), pseudo=cfg.sig(indices))
        audit.extend(records)
    assert len(scores) == 32
    return scores, audit, observed


def build():
    prior, previous = first.restore(SOURCE)
    scores, logs, design = derive(prior, previous)
    policies, calls, sets = old.L.grade_rules(scores, previous['frequency'][TR:], D.validation())
    keep = {k: previous[k] for k in ('exposure', 'frequency', 'nearest', 'affinity')}
    arrays = dict(
        methods=np.array(list(scores)),
        scores=np.column_stack(list(scores.values())),
        grouped=np.array([], dtype='U1'),
        oof=np.empty((TR, 0)),
        decisions=calls,
        calibrated_sets=sets,
        **keep,
    )
    for k in (*PRIOR, 'network_mean', 'combined_lower'):
        u = list(scores).index(k)
        v = prior['methods'].index(k)
        np.testing.assert_array_equal(calls[:, :, u], previous['decisions'][:, :, v])
        np.testing.assert_array_equal(sets[:, :, :, u], previous['calibrated_sets'][:, :, :, v])
    return dict(
        source=code(),
        reviewed=False,
        training=TR,
        validation=VA,
        application=TE,
        development='previously_reviewed_F5',
        primary=CHOICE,
        replication=PLUS,
        scale=SCALE,
        assignment=PSEUDO,
        base=BASE,
        validation_labels=cfg.sig(D.validation()),
        references=logs,
        design=design,
        methods=list(scores),
        policies=policies,
        vectors={k: cfg.sig(v) for k, v in arrays.items()},
        scores={k: cfg.sig(v) for k, v in scores.items()},
    ), arrays


def lock():
    assert __debug__ and 'F5_REVIEW' not in os.environ and not FOLDER.exists()
    card, arrays = build()
    FOLDER.mkdir(parents=True, exist_ok=False)
    cfg.save(FOLDER / 'choices.npz', arrays)
    cfg.save(FOLDER / 'lock.json', dict(card, out=cfg.sha(FOLDER / 'choices.npz')))
    print('Sealed', len(card['methods']), cfg.sha(FOLDER / 'lock.json'))


def restore(pin):
    assert __debug__ and cfg.sha(FOLDER / 'lock.json') == pin
    card = cfg.load(FOLDER / 'lock.json')
    assert card['out'] == cfg.sha(FOLDER / 'choices.npz')
    expected, exact = build()
    assert card == dict(expected, out=card['out'])
    with np.load(FOLDER / 'choices.npz', allow_pickle=False) as z:
        assert set(z.files) == set(exact)
        for k, v in exact.items():
            np.testing.assert_array_equal(v, z[k])
    return card, exact


if __name__ == '__main__':
    with threadpool_limits(1):
        lock()
