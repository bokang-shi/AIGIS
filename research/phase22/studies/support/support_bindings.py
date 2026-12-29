"""Portable private bindings and CPU reproduction for the three inductive studies."""

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
FAMILY = Path(os.environ.get('F5_FAMILY_CODE', HERE.parent / 'family')).resolve()
sys.path.insert(0, str(FAMILY))
import family_bindings as family

digest = family.digest
BASE = family.BASE_CODE
SOURCES = HERE / 'sources.json'
BINDINGS = HERE / 'bindings.json'
GROUPS = ('directA', 'densityA', 'rankA')
if not __debug__:
    raise RuntimeError('Checks require Python assertions. Leave optimization disabled.')


def read(path):
    return json.loads(path.read_bytes())


def material(name):
    root = Path(os.environ['F5_SUPPORT']).resolve()
    if root.is_relative_to(HERE.parent) or root.is_relative_to(FAMILY.parent):
        raise ValueError('Use authorised F5_SUPPORT outside the source tree.')
    return root / name


def results(name):
    root = Path(os.environ['F5_SUPPORT_REPLAY']).resolve()
    avoid = (HERE.parent, FAMILY.parent, material(''), family.material(), family.results(''))
    if any(root.is_relative_to(parent) for parent in avoid):
        raise ValueError('Use separate F5_SUPPORT_REPLAY, outside source and private input paths.')
    return root / name


def verify():
    family.verify()
    index = read(SOURCES)
    for k, v in index['files'].items():
        assert digest(HERE / k) == v['sha256'], k
    for k, h in index['sibling'].items():
        assert digest(FAMILY / k) == h, k
    print('Verified', len(index['files']), 'operator files and', len(index['sibling']), 'sibling bindings')


def base_seal():
    spec = family.BINDINGS['expected']['nearA']
    folder = family.results('nearA') / 'locked'
    for k, h in spec['payloads'].items():
        assert digest(folder / k) == h, k
    return digest(folder / 'lock.json')


def archive():
    assert 'F5_REVIEW' not in os.environ
    verify()
    base_seal()
    for variant in GROUPS:
        p = read(BINDINGS)['files'][variant]
        for k, h in p.items():
            assert digest(material(variant) / k) == h, k
    print('Checked previously fitted margins and matching 25-block controls')


def check_release(folder, keys, cfg, plan, receipt, study=None):
    assert (
        plan['source'] == receipt['source']
        and plan['inputs'] == receipt.get('inputs', plan['inputs']) == cfg.prior.FORMAT
    )
    expected = read(BINDINGS)['files'][folder.name]
    if keys['receipt.json'] == expected['receipt.json']:
        assert keys == expected
        assert plan['source'] == read(BINDINGS)['original_fit_sources'][folder.name]
    else:
        assert os.environ.get('F5_NEW_FITS') == '1' and plan['source'] == (cfg if study is None else study).sources()


def compare():
    verify()
    for variant in (*GROUPS, 'confidenceA', 'corroboratedA'):
        spec = read(BINDINGS)['expected'][variant]
        location = results(variant) / 'locked'
        for k, h in spec['payloads'].items():
            assert digest(location / k) == h, (variant, k)
        if 'evidence' in spec:
            evidence = read(location.parent / 'evidence.json')
            assert digest(location.parent / 'evidence.npz') == evidence['sha256'] == spec['evidence']['sha256']
            assert evidence['vectors'] == spec['evidence']['vectors']
        card = read(location / 'lock.json')
        assert card['vectors'] == spec['vectors'] and card['scores'] == spec['scores']
        print('Recovered', variant, 'decisions, new seal', digest(location / 'lock.json'))


def compare_tables():
    verify()
    for variant in (*GROUPS, 'confidenceA', 'corroboratedA'):
        spec = read(BINDINGS)['expected'][variant]
        groups = ['public', 'intervals']
        if variant in ('rankA', 'confidenceA'):
            groups.append('partial' if variant == 'rankA' else 'affinity')
        for group in groups:
            folder = results(variant) / group
            for k, h in spec[group].items():
                assert digest(folder / k) == h, (variant, k)
            print('Recovered', variant, group, len(spec[group]), 'tables')


def launch(kind):
    verify()
    assert 'F5_REVIEW' not in os.environ and os.environ.get('F5_NEW_FITS') == '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    if kind == 'support':
        import support_packet22 as cfg
        import support_train22 as train
    elif kind == 'density':
        import density_packet22 as cfg
        import density_train22 as train
    elif kind == 'rank':
        import support_packet22 as cfg
        import rank_train22 as train
    else:
        raise ValueError(kind)
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('prepare', 'worker', 'combine'))
    parser.add_argument('--slot', type=int, choices=range(5))
    args = parser.parse_args()
    assert (args.action == 'worker') == (args.slot is not None)
    inputs = family.material('materialsA')
    home = material(train.VARIANT if kind == 'rank' else cfg.VARIANT)
    base = family.material('nearA')
    if (home / 'receipt.json').exists() or (home / 'locked').exists():
        raise FileExistsError('A completed study is present. Keep issued margins and select a new destination.')
    if args.action == 'prepare':
        if kind == 'rank':
            train.setup(base, home, inputs)
        else:
            cfg.setup(inputs, home)
    elif args.action == 'worker':
        # Reconstruct the protected twelve matrices only in this worker's private temporary space.
        with tempfile.TemporaryDirectory() as scratch:
            cfg.prior.unpack(inputs, Path(scratch))
            if kind == 'rank':
                with train.s.threadpool_limits(1, user_api='blas'):
                    train.run(base, home, inputs, args.slot)
            else:
                train.run(home, inputs, args.slot)
    elif kind == 'rank':
        train.audit(base, home, inputs)
    else:
        train.audit(home, inputs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    actions = {'verify': verify, 'archive': archive, 'compare': compare, 'tables': compare_tables}
    parser.add_argument('action', choices=tuple(actions))
    actions[parser.parse_args().action]()
