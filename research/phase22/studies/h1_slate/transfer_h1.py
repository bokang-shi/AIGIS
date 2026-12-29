"""Research-only replay from frozen H1 rank proposals. This file never imports an outcomes reader."""

import argparse
from pathlib import Path
import numpy as np

import paths_h1 as p
import history_h1 as h

PUBLISHED = {
    'strict_corrected': '05a2681724f1e37498e0a3d8cf50d1fb6dfe912e7b0fb30060ec42a2feacc4b2',
    'certain_corrected': '4ac0dd0f8d65678fdcb58be84b1d56307da6a02ee85ee74aabc7e32735dc182a',
    'anchor_only': 'ae009c1b200ab176426f32396f5c1d1e5f4ff55379399d4efbe48fc210e09229',
    'report_relative': 'ca4d019da7803d14a8d0c7857ed4c00945a8ef1930ca68123d690a136ca96110',
    'report_absolute': '675218a46e27dcc094cab2aae2a1ecbf71ca470427af473552ed8acbc1de8939',
    'report_slack': 'dfc20e4aeefb78005df2f381b2d3aac5bffe7a6ce632ec93c869c44ce06c8f3a',
    'paper_bound': 'c04f700de79d5d052cd67cd5cbbbbe9245ee90f15ee59f0b481352be0cdf3391',
    'report_mean': '69075e1ea59200a802a4c6a04f597b6cda5f4e33adf022e66d693c657cae9f1e',
    'report_worst': '4889feec0b0cf69d8a804282627ad3eba94406c7e4789ee05c84df8ae1a03795',
    'both_slack': 'c2d982ded2c650d4fdcd32cb08f4d612c2d2cc6b6124edfae9658098648c978a',
    'both_bound': '668bbbbc7f2d7608d554c34020434f8e9feb0330a1ee044ba8ae2c5d3a5326b3',
}
MARK = '7e4c18fd2445b6aa2bb4e53644a0972eecfaab940cb5ae0f483439e405f1a538'
MODES = tuple(PUBLISHED)[3:]


def control(source):
    if source is None:
        return None
    # The only optional input is a mask over ChEMBL 34 training rows.
    with np.load(source / 'filters.npz', allow_pickle=False) as z:
        drop = z['drop']
    assert drop.shape == (639648,) and drop.dtype == bool and p.sig(drop) == MARK
    return drop


def majority(ids, field, mapper, s, c):
    def known(order):
        eq = order[:, :, None] == ids[:, None, :]
        rows = np.arange(len(ids))[:, None]
        y = field[rows, eq.argmax(2)]
        return eq.any(2) & np.isfinite(y).all(2), y[:, :, 3]

    sa, _ = known(s)
    ca, cf = known(c)
    overlap = s[:, :, None] == c[:, None, :]
    kept = overlap.any(2)
    offer = ~overlap.any(1)
    anchor = s[np.arange(len(s)), kept.argmax(1)]
    gate = offer.any(1) & kept.any(1) & (mapper[anchor] != p.PROTEINS)
    return gate & (kept | sa).all(1) & (~offer | (ca & (cf > 0.5))).all(1)


def anchors(batch):
    names, orders, study, relations, guard, link = p.s.source()
    with np.load(p.s.SOURCE / 'public.npz') as z:
        legal = z['allowed']
    assert legal.sum() == 2117 and (link >= 0).sum() == 2103 and guard.sum() == 6
    mapped = np.where(link >= 0, link, p.PROTEINS).astype('i8')
    relations = {'aligned': relations['aligned']}
    family = p.rare.context(relations, study, link)
    fields = p.assays.load()
    assert fields.shape == (1881132, 4) and np.isfinite(fields).all(1).sum() == 1878423
    output = []
    ptr = 0
    for start in range(0, p.N, batch):
        part = slice(start, start + batch)
        x = p.lists.metadata(orders[part], names, relations)
        raw = np.full((*x.ids.shape, 4), np.nan, 'f')
        use = x.ids >= 0
        end = ptr + int(use.sum())
        raw[use] = fields[ptr:end]
        ptr = end
        assert not np.isfinite(raw[guard[part]]).any()

        def select(slots):
            return p.rare.choose(
                x.ids, x.votes, x.rank, slots, study, relations, guard[part], link, p.rare.RULES['selective'], family
            )

        strict = select(p.lists.position(x, 'XIX_stringent'))
        certain = select(p.assays.rerank(x, p.assays.RUNS['certain'], raw))
        eligible = majority(x.ids, raw, mapped, strict, certain)
        assert not eligible[guard[part]].any()
        output.append((strict, certain, eligible))
    assert ptr == len(fields)
    s, c, g = (np.concatenate(x) for x in zip(*output))
    assert g.sum() == 68190
    return s, c, g, mapped, legal


def use(g, s, c):
    return np.where(g[:, None], c, s).astype('<i2')


def build(drop=None, batch=1536):
    s, c, g, mapped, legal = anchors(batch)
    out = {'strict_corrected': s, 'certain_corrected': c, 'anchor_only': use(g, s, c)}
    for key, values in out.items():
        assert p.sig(values) == PUBLISHED[key], key
    counts = []
    choices = []
    for prefix, excluded in [('', None)] if drop is None else [('', None), ('pruned_', drop)]:
        bank = h.banks(excluded)
        counts.extend([dict(regime=prefix.rstrip('_') or 'original', **b.descriptive) for b in bank.values()])
        acts = {key: [] for key in MODES}
        for start in range(0, p.N, batch):
            i = slice(start, start + batch)
            decision = h.choices(bank, mapped, s[i], c[i], g[i])
            for key in acts:
                acts[key].append(decision[key])
        for key, blocks in acts.items():
            vote = np.concatenate(blocks)
            assert not vote[~g].any()
            final = use(vote, s, c)
            out[prefix + key] = final
            if not prefix:
                assert p.sig(final) == PUBLISHED[key], key
            changes = final != s
            assert np.array_equal(vote, changes.any(1))
            choices.append(
                dict(
                    method=prefix + key,
                    chosen_c=int(vote.sum()),
                    leaders=int(changes[:, 0].sum()),
                    ranks=int(changes.sum()),
                    changed_after_pruning=int((out[key] != final).any(1).sum()),
                )
            )
    for z in out.values():
        assert z.shape == (p.N, 10) and z.min() >= 0 and legal[z].all()
        assert (np.diff(np.sort(z, axis=1), axis=1) > 0).all()
    return out, counts, choices


def issue(dest, source, batch):
    if dest.exists() or not 1 <= batch <= 4096:
        raise ValueError('Use a fresh output directory and 1 to 4,096 rows per block.')
    drop = control(source)
    out, counts, choices = build(drop, batch)
    dest.mkdir(exist_ok=False, parents=True)
    np.savez_compressed(dest / 'orders.npz', **out)
    p.tab(dest / 'banks.tsv', counts)
    p.tab(dest / 'votes.tsv', choices)
    docs = ['paths_h1.py', 'history_h1.py', 'transfer_h1.py']
    card = dict(
        scope='H1 development archive only',
        outcomes=False,
        competitors=False,
        queries=p.N,
        budget=10,
        common=2117,
        warning='Inherited response and nomination components unchanged. No independent evaluation.',
        source={**p.MODULES, **{name: p.sha(p.HERE / name) for name in docs}},
        archives={
            **{k.name: v for k, v in p.s.PINS.items()},
            'training.json': p.HISTORY,
            'compact.json': p.assays.BIND,
        },
        excluded=None if drop is None else p.sig(drop),
        hashes={k: p.sig(v) for k, v in out.items()},
        files={name: p.sha(dest / name) for name in ['votes.tsv', 'banks.tsv', 'orders.npz']},
    )
    p.write(dest / 'issued.json', card)
    print('Verified', len(out), 'orders', p.sha(dest / 'issued.json'))


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--screen', type=Path)
    cli.add_argument('--batch', type=int, default=1536)
    params = cli.parse_args()
    issue(params.out, params.screen, params.batch)
