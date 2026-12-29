"""Audit endpoint permutations without reading any development outcome."""

from pathlib import Path
import argparse
import os
import csv
import numpy as np
import cold_roles22 as r
import degree_edges22 as e

c = r.c
PATH_PIN = 'ae4cd511eafaf6ae97be389776def62f23382d26826a615226268e6dfb264a4f'


def save(path, rows):
    fields = list(rows[0])
    assert all(list(rec) == fields for rec in rows)
    with path.open('x', encoding='utf8', newline='') as fp:
        writer = csv.DictWriter(fp, fieldnames=fields, delimiter='\t', lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def signed(base, hist, parent, paths):
    assert __debug__ and 'F5_REVIEW' not in os.environ
    assert c.digest(paths / 'receipt.json') == PATH_PIN
    card = c.read(paths / 'receipt.json')
    assert card['design'] == c.digest(paths / 'design.json')
    assert card['topology'] == c.digest(paths / 'topologies.json')
    definition = c.read(paths / 'design.json')
    assert c.digest(parent / 'receipt.json') == definition['previous']
    assert c.read(parent / 'receipt.json')['roles'] == c.digest(parent / 'roles.json')
    inputs = e.source.packet(base, hist)
    edges = c.read(parent / 'roles.json')['membership']
    network = c.read(paths / 'topologies.json')['roles']
    summary = []
    for initial, extra in zip(edges, network, strict=True):
        i, j = initial['A'], initial['B']
        bank, _, _ = e.schema(inputs, i, j)
        assert c.vector(bank.astype('i4')) == initial['fit'] == extra['fit']
        for k, entry in enumerate(extra['profiles']):
            selection = bank[inputs['y'][bank] == k]
            d = inputs['d'][selection]
            t = inputs['t'][selection]
            order = np.random.default_rng([e.SEED, i, j, k]).permutation(len(selection))
            assert initial['permutations'][k] == c.vector(order.astype('i4'))
            checks = r.turnover(d, t, order)
            assert checks[0]['rows'] == entry['training']
            assert (
                checks[0]['distinct_before'] == entry['edges'] and checks[0]['distinct_after'] == entry['control_edges']
            )
            summary.extend([dict(A=i, B=j, outcome=k, **rec) for rec in checks])
    assert len(summary) == 300
    return summary


def aggregate(summary, keys=('outcome', 'axis', 'subset')):
    result = []
    groups = sorted(set(tuple(rec[k] for k in keys) for rec in summary))
    for target in groups:
        keep = [rec for rec in summary if all(rec[k] == v for k, v in zip(keys, target, strict=True))]
        out = dict(zip(keys, target, strict=True))
        out.update(
            banks=len(keep),
            smallest_cutoff=min(rec['minimum_degree'] for rec in keep),
            largest_cutoff=max(rec['minimum_degree'] for rec in keep),
        )
        for key in (
            'entities',
            'rows',
            'changed_slots',
            'changed_pairs',
            'distinct_before',
            'distinct_after',
            'repeat_before',
            'repeat_after',
        ):
            out[key] = sum(rec[key] for rec in keep)
        out['slot_fraction'] = out['changed_slots'] / out['rows']
        out['pair_fraction'] = out['changed_pairs'] / out['rows']
        result.append(out)
    return result


def assess(base, hist, parent, paths):
    detail = signed(base, hist, parent, paths)
    out = paths / 'movement'
    grouped = aggregate(detail)
    out.mkdir()
    files = {}
    for name, rows in [('banks', detail), ('pooled', grouped)]:
        target = out / (name + '.tsv')
        save(target, rows)
        files[target.name] = dict(sha256=c.digest(target), rows=len(rows))
    c.save(
        out / 'manifest.json',
        dict(roles=PATH_PIN, code=c.digest(Path(__file__)), count=c.digest(c.HERE / 'cold_roles22.py'), files=files),
    )
    print('Verified movement and multiplicity across all 50 graph/control pairs', c.digest(out / 'manifest.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('base', 'forecasts', 'previous', 'paths'):
        parser.add_argument('--' + name, required=True, type=Path)
    opt = parser.parse_args()
    assess(opt.base, opt.forecasts, opt.previous, opt.paths)
