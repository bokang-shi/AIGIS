"""Minority historical risk interventions. No outcome readers or benchmark labels."""

import argparse
from pathlib import Path
import numpy as np

import history_h1 as h
import paths_h1 as p
import transfer_h1 as t

ROOT = p.BASE / 'slate'
PROTOCOL = 'SOURCES.md'
SOURCE = 'fcea98853de41ab07b900d85003f61ff9b5a1acb38a586f91023cf1bda48ff97'
A = 'pruned_report_slack'
B = 'pruned_paper_bound'
PRIMARY = 'separate'
# Test, number exposed to challenge, maximum exchanges, alternative support.
RULES = {
    PRIMARY: ('separate', 10, 2, 'positive'),
    'earliest': ('separate', 3, 2, 'positive'),
    'preserve': ('separate', 10, 1, 'positive'),
    'document': ('document', 10, 2, 'positive'),
    'quiet': ('quiet', 10, 2, 'positive'),
    'mass': ('weak', 10, 2, 'positive'),
    'minority': ('adverse', 10, 2, 'positive'),
    'low_confidence': ('unstable', 10, 2, 'positive'),
    'few_sources': ('document', 3, 2, 'positive'),
    'stronger_alternative': ('document', 10, 2, 'margin'),
    'competition': ('separate', 10, 2, 'strict'),
    'calibrated': ('marginal', 10, 2, 'positive'),
    'bound': ('bound', 10, 2, 'positive'),
    'disagree': ('distrust', 10, 2, 'positive'),
    'uncertain_below': ('tail', 10, 2, 'positive'),
    'leader_only': ('none', 1, 1, 'positive'),
    'control': ('none', 1, 1, 'positive'),
}


def sources():
    return {
        k: p.sha(p.HERE / k) for k in [PROTOCOL, 'paths_h1.py', 'history_h1.py', 'transfer_h1.py', 'issue_sources22.py']
    }


def information(x, y, bank, paper, mapper, guard):
    ids = x.ids
    mask = ids >= 0
    risk9 = np.zeros(ids.shape, bool)
    risk14 = np.zeros_like(risk9)
    other = np.zeros_like(risk9)
    early = np.zeros_like(risk9)
    risk9[x.row, p.lists.position(x, 'risk9')] = True
    risk14[x.row, p.lists.position(x, 'risk14')] = True
    for mode in ['XIX_stringent', 'XIX_measured', 'balanced', 'leader']:
        mark = p.lists.position(x, mode)
        other[x.row, mark] = True
        early[x.row, mark[:, :3]] = True
    signed, risk, spread, yes = y.transpose(2, 0, 1)
    valid = mask & np.isfinite(y).all(2) & ~guard[:, None]
    uncertain = signed < spread
    absent = ~risk14
    untrained = bank.total[mapper[ids]] < p.PRIOR
    sparse = uncertain & untrained
    both = absent & ~risk9
    low = untrained & (signed < 2 * spread)
    qualified = absent & (yes < 1.0)
    short = paper.total[mapper[ids]] < p.PRIOR
    limited = short & (signed < 2 * spread) & (yes < 1.0)
    neg = risk >= 0.5
    contests = {
        'separate': neg | (limited & (risk > bank.centre)),
        'document': neg | limited,
        'quiet': neg | (short & uncertain),
        'weak': neg,
        'adverse': yes <= 0.5,
        'unstable': neg | (limited & (risk > bank.mean[mapper[ids]])),
        'marginal': neg | (limited & (risk > paper.centre)),
        'bound': neg | (limited & (paper.mean[mapper[ids]] > paper.centre)),
        'distrust': neg | (limited & (~risk14 | ~risk9)),
        'qualified': qualified | low,
        'combined2': absent | low,
        'incumbent': qualified | sparse,
        'sparse_two': low,
        'double2': both | low,
        'hard': qualified | (risk > bank.centre),
        'tail': low | (risk > 0.5),
        'extended': (risk > 0.5) | low | (absent & (yes <= 0.5)),
        'combined': absent | sparse,
        'veto': absent,
        'deviation': sparse,
        'double': both,
        'no_count': absent | uncertain,
        'agreement': absent & ((yes < 1.0) | untrained),
        'uncertain': uncertain,
        'minority': yes <= 0.5,
        'none': np.zeros_like(valid),
    }
    directions = {k: valid & v for k, v in contests.items()}
    offer = (risk14 | other) & valid
    score = x.trusted * (1.0 - np.nan_to_num(risk)) * np.nan_to_num(yes)
    accept = offer & (yes > 0.5)
    candidates = {
        'positive': np.where(accept, score, -1.0),
        'margin': np.where(accept & ~uncertain, score, -1.0),
        'strict': np.where(accept & (risk14 | early), score, -1.0),
        'prior': np.where(offer, x.trusted, -1.0),
    }
    return directions, candidates


def route(ids, initial, eligible, lead, challengers, top, n):
    # Match in original priority order. An out-of-union resident has no opinion and stays.
    matches = initial[:, :, None] == ids[:, None, :]
    permit = (matches & eligible[:, None, :]).any(2)
    permit[:, top:] = False
    permit[:, 0] |= (matches[:, 0] & lead).any(1)
    available = np.where(~matches.any(1), challengers, -1.0)
    ranked = np.argsort(-available, axis=1, kind='stable')[:, :n]
    count = (np.take_along_axis(available, ranked, axis=1) >= 0).sum(1)
    remove = permit & (permit.cumsum(1) <= count[:, None])
    total = remove.sum(1)
    result = initial.copy()
    retained = ~remove
    row, col = np.nonzero(retained)
    result[row, (retained.cumsum(1) - 1)[row, col]] = initial[row, col]
    i, j = np.nonzero(np.arange(n)[None, :] < total[:, None])
    result[i, 10 - total[i] + j] = ids[i, ranked[i, j]]
    assert np.all(result >= 0) and np.all(np.diff(np.sort(result, axis=1), axis=1) > 0)
    assert ((result != initial).any(1) == (total > 0)).all()
    return result, remove, permit


def blocks(run, screen):
    card = p.checked(run / 'issued.json', SOURCE)
    assert not card['outcomes'] and not card['competitors'] and card['excluded'] == t.MARK
    with np.load(p.pin(run / 'orders.npz', card['files']['orders.npz'])) as z:
        arms = {'': z[A], 'paper_': z[B]}
        s0, c0 = z['strict_corrected'], z['certain_corrected']
    with np.load(p.pin(p.s.SOURCE / 'public.npz', p.s.PINS[p.s.SOURCE / 'public.npz'])) as z:
        orders, names, guard, link, allowed = z['order'], z['names'].tolist(), z['guard'], z['link'], z['allowed']
    y = p.assays.load()
    banks = h.banks(t.control(screen))
    bank, paper = banks['report'], banks['paper']
    mapper = np.where(link >= 0, link, p.PROTEINS).astype('i8')
    ptr = 0
    result = {}
    counts = {}
    for start in range(0, p.N, 1536):
        part = slice(start, start + 1536)
        x = p.lists.metadata(orders[part], names, {'aligned': None})
        fields = np.full((*x.ids.shape, 4), np.nan, 'f')
        valid = x.ids >= 0
        end = ptr + int(valid.sum())
        fields[valid] = y[ptr:end]
        ptr = end
        gates, offers = information(x, fields, bank, paper, mapper, guard[part])
        original_s = orders[part, names.index('XIX_stringent')]
        original_c = x.ids[x.row, p.assays.rerank(x, p.assays.RUNS['certain'], fields)]
        for prefix, base in arms.items():
            s = (base[part] == s0[part]).all(1)
            c = (base[part] == c0[part]).all(1)
            assert (s | c).all()
            protect = (s & (base[part] != original_s).any(1)) | (c & (base[part] != original_c).any(1))
            for name, (policy, top, n, alt) in RULES.items():
                key = prefix + name
                chosen, remove, permit = route(
                    x.ids,
                    base[part],
                    gates[policy] & ~protect[:, None],
                    gates['qualified' if name != 'control' else 'none'] & ~protect[:, None],
                    offers[alt],
                    top,
                    n,
                )
                np.testing.assert_array_equal(chosen[protect], base[part][protect])
                assert not remove[guard[part]].any() and allowed[chosen].all()
                result.setdefault(key, []).append(chosen)
                c = counts.setdefault(key, np.zeros(4, dtype='i8'))
                c += np.array([permit.any(1).sum(), remove.any(1).sum(), remove.sum(), remove[:, 0].sum()])
    assert ptr == len(y)
    outputs = {k: np.concatenate(v) for k, v in result.items()}
    for prefix, base in arms.items():
        np.testing.assert_array_equal(base, outputs[prefix + 'control'])
    summary = [
        dict(method=k, eligible_rows=v[0], changed_rows=v[1], slots=v[2], leaders=v[3]) for k, v in counts.items()
    ]
    return outputs, summary


def issue(run, screen, dest):
    assert not dest.exists()
    outputs, summary = blocks(run, screen)
    dest.mkdir(parents=True)
    np.savez_compressed(dest / 'orders.npz', **outputs)
    p.tab(dest / 'edits.tsv', summary)
    p.write(
        dest / 'issued.json',
        dict(
            base=SOURCE,
            protocol=sources(),
            primary=PRIMARY,
            outcomes=False,
            competitors=False,
            source_mask=t.MARK,
            orders=p.sha(dest / 'orders.npz'),
            edits=p.sha(dest / 'edits.tsv'),
            rules=RULES,
            hashes={k: p.sig(v) for k, v in outputs.items()},
        ),
    )
    print('Issued', len(outputs), p.sha(dest / 'issued.json'))


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--run', type=Path, default=ROOT / 'transferA')
    cli.add_argument('--screen', type=Path, default=ROOT / 'exposureA')
    cli.add_argument('--out', type=Path, default=ROOT / 'sourceA')
    options = cli.parse_args()
    issue(options.run, options.screen, options.out)
