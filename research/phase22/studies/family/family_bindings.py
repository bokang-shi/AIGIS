"""Explicit private study roots, archive checks and scheduler-independent CPU drivers."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE_CODE = Path(os.environ.get('F5_STUDY', HERE.parent / 'f5')).resolve()
sys.path.insert(0, str(BASE_CODE))
BINDINGS = json.loads((HERE / 'bindings.json').read_bytes())
if not __debug__:
    raise RuntimeError('Reproduction relies on assertions. Do not run with optimization enabled.')


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def material(name=''):
    root = Path(os.environ['F5_FAMILY']).resolve()
    if root.is_relative_to(HERE.parent):
        raise ValueError('Use a private F5_FAMILY root outside the research sources.')
    return root / name


def results(name):
    out = Path(os.environ['F5_REPLAY']).resolve()
    if out.is_relative_to(HERE.parent) or out.is_relative_to(material()):
        raise ValueError('Use a fresh F5_REPLAY directory outside both source and input trees.')
    return out / name


def canonical_input(path, expected):
    source = json.loads((HERE / 'sources.json').read_bytes())['files']['inputs_family22.py']
    data = json.loads(path.read_bytes())
    assert digest(HERE / 'inputs_family22.py') == source['sha256']
    assert data['source'] in {source['original_sha256'], source['sha256']}
    # Identify the material independently of the two permitted packing script versions.
    data['source'] = source['original_sha256']
    body = json.dumps(data, indent=1, sort_keys=True) + '\n'
    assert hashlib.sha256(body.encode()).hexdigest() == expected


def check_release(folder, program, issued):
    stored = BINDINGS['F5_FAMILY'][folder.name]
    observed = {name: digest(folder / name) for name in stored}
    if observed['receipt.json'] == stored['receipt.json']:
        assert stored == observed
    else:
        assert issued == program and os.environ.get('F5_NEW_FITS') == '1'
    return observed


def verify():
    index = json.loads((HERE / 'sources.json').read_bytes())
    for name, item in index['files'].items():
        assert digest(HERE / name) == item['sha256'], name
    for name, h in index['f5'].items():
        assert digest(BASE_CODE / name) == h, name
    print('Verified', len(index['files']), 'study files and', len(index['f5']), 'F5 dependencies')


def archive():
    verify()
    assert 'F5_REVIEW' not in os.environ
    for subdir, files in BINDINGS['F5_FAMILY'].items():
        for name, h in files.items():
            assert digest(material(subdir) / name) == h, name
    cache = Path(os.environ['F5_CACHE'])
    for name, h in BINDINGS['F5_CACHE'].items():
        assert digest(cache / name) == h, name
    print('Verified archived inputs, model margins, assignments and H/D controls')


def compare():
    verify()
    for variant, spec in BINDINGS['expected'].items():
        location = results(variant) / 'locked'
        for name, h in spec['payloads'].items():
            assert digest(location / name) == h, (variant, name)
        print(variant, 'payloads match', 'new seal', digest(location / 'lock.json'))


def launch(kind):
    verify()
    assert 'F5_REVIEW' not in os.environ
    if os.environ.get('F5_NEW_FITS') != '1':
        raise ValueError('Set F5_NEW_FITS=1 only in a separate private fit directory.')
    import assignment_family22 as a
    import learn_family22 as matched
    import near_family22 as near
    import route_family22 as routes

    modes = {'family': matched, 'near': near, 'route': routes}
    m = modes[kind]
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('prepare', 'worker', 'combine'))
    parser.add_argument('--slot', type=int, choices=range(5))
    args = parser.parse_args()
    assert (args.action == 'worker') == (args.slot is not None)
    base = material(matched.VARIANT)
    target = material(m.VARIANT)
    receipt = target / 'receipt.json'
    if receipt.exists():
        raise FileExistsError('A completed study already occupies the destination.')
    if target == base and any((base / file).is_file() for file in ['locked/lock.json']):
        raise FileExistsError('A lock exists in the training destination.')
    inputs = material('materialsA')
    a.metadata(inputs)
    prep = matched.design if kind == 'family' else near.setup
    if args.action == 'worker':
        with matched.threadpool_limits(1, user_api='blas'):
            if kind == 'route':
                m.process(base, target, inputs, args.slot)
            else:
                m.run(target, inputs, args.slot)
    else:
        with matched.threadpool_limits(1):
            if kind == 'route':
                m.setup(base)
                if args.action == 'combine':
                    m.audit(base, target, inputs)
            else:
                reference = prep(target, inputs)
                if args.action == 'combine':
                    m.audit(target, inputs, reference)
    if args.action == 'combine':
        print('Receipt', digest(receipt))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('task', choices=('verify', 'archive', 'compare'))
    {'verify': verify, 'archive': archive, 'compare': compare}[parser.parse_args().task]()
