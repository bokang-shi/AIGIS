"""Check the screened-set Kd source deletion while keeping the entire 55-cell menu."""

import argparse
from pathlib import Path
import numpy as np
import assess_h1 as a
import issue_dissent22 as study

p = study.p


def screen_only(flags):
    return {'screened': flags['strict']}


def grade(dest, run, screen, seal):
    out = dest / 'grades'
    assert not out.exists()
    card = p.checked(dest / 'issued.json', seal)
    assert card['base'] == study.SOURCE and card['protocol'] == study.sources()
    assert not card['outcomes'] and not card['competitors'] and card['source_mask'] == study.t.MARK
    with np.load(p.pin(dest / 'orders.npz', card['orders'])) as z:
        policies = {k: z[k] for k in z.files}
    assert card['hashes'] == {k: p.sig(v) for k, v in policies.items()}
    e, prior, assays, sc, truth, direct, flags = a.read_outputs(run, screen)
    fixed = {k: prior[k] for k in (*a.NAMES.values(), *a.ROLES)}
    np.testing.assert_array_equal(policies['control'], fixed[study.A])
    np.testing.assert_array_equal(policies['paper_control'], fixed[study.B])
    order = {**fixed, **policies}
    original = a.ROLES, a.subsets
    a.ROLES = (*a.ROLES, *policies)
    a.subsets = screen_only
    try:
        tables = a.assessments(e, order, assays, sc, direct, flags)
        tables['retrieval'] = a.compare_retrieval(order, sc, truth, flags)
    finally:
        a.ROLES, a.subsets = original
    summary = []
    rows = tables['comparisons']
    for name in (*a.ROLES, *policies):
        group = [r for r in rows if r['method'] == name]
        assert len(group) == 55

        def measure(endpoint, metric):
            return next(r for r in group if r['endpoint'] == endpoint and r['metric'] == metric)

        def omit(metric):
            return next(
                r
                for r in tables['kd_source_pairs']
                if r['method'] == name and r['metric'] == metric and r['reference'] == 'ppb3_max'
            )

        weak = omit('weak_returned')
        active = omit('active_found')
        assert weak['omit_largest_n'] == 134 and round(weak['omit_largest_base'] * 134) == 19

        def retrieval(metric):
            return next(r for r in tables['retrieval'] if r['method'] == name and r['metric'] == metric)

        summary.append(
            dict(
                method=name,
                wins=sum(r['direction'] == 'win' for r in group),
                ties=sum(r['direction'] == 'tie' for r in group),
                nominal=sum(r['low'] > 0 for r in group),
                kd_active=measure('Kd', 'active_found')['numerator'],
                kd_weak=measure('Kd', 'weak_returned')['numerator'],
                kd_pref=measure('Kd', 'preference')['mean'],
                drop_active=round(active['omit_largest_mean'] * active['omit_largest_n']),
                drop_weak=round(weak['omit_largest_mean'] * weak['omit_largest_n']),
                drop_pref=omit('preference')['omit_largest_mean'],
                weak_drop_wins=weak['wins'],
                weak_drop_losses=weak['losses'],
                binding_active=measure('Binding', 'active_found')['numerator'],
                binding_weak=measure('Binding', 'weak_returned')['numerator'],
                ic50_weak=measure('IC50', 'weak_returned')['numerator'],
                map10=retrieval('map10')['value'],
                hit1=retrieval('hit1')['value'],
                targets=retrieval('recovered')['total'],
            )
        )
    tables['summary'] = summary
    out.mkdir(exist_ok=False)
    files = {}
    for key, data in tables.items():
        p.tab(out / (key + '.tsv'), data)
        files[key] = p.sha(out / (key + '.tsv'))
    p.write(
        out / 'receipt.json',
        dict(
            orders=seal,
            program=p.sha(Path(__file__)),
            assess=p.sha(p.HERE / 'assess_h1.py'),
            source=study.SOURCE,
            tables=files,
            original=a.HISTORICAL,
            reader=a.READER,
            sample=a.PINS['strict'],
        ),
    )
    print('Graded', len(policies), p.sha(out / 'receipt.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, default=study.ROOT / 'transferA')
    parser.add_argument('--screen', type=Path, default=study.ROOT / 'exposureA')
    parser.add_argument('--out', type=Path, default=study.ROOT / 'dissentA')
    parser.add_argument('--seal', required=True)
    values = parser.parse_args()
    grade(values.out, values.run, values.screen, values.seal)
