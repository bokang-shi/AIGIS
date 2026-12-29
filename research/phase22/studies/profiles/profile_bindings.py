"""Offline dependencies for the historical D-profile development study."""

from pathlib import Path
import argparse
import hashlib
import json
import os

HERE = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError('Use Python with assertions enabled.')
META = json.loads((HERE / 'sources.json').read_bytes())
PINS = json.loads((HERE / 'bindings.json').read_bytes())
FRESH = os.environ.get('C2_NEW_FITS') == '1'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path, digest):
    assert sha(path) == digest, path.name
    return json.loads(path.read_bytes())


def output(original):
    root = Path(os.environ['C2_OUTPUT']).resolve()
    if root.is_relative_to(HERE.parent) or root.is_relative_to(original.resolve()):
        raise ValueError('Use a new C2_OUTPUT root outside the studies and archive directories.')
    return root


def source(kind):
    ref = META['files'][kind]
    assert sha(HERE / kind) == ref['sha256'], kind
    return ref['original_sha256']


def recorded(current):
    if FRESH:
        return current
    return {name: source(name) for name in current}


def archive(runtime):
    for name, h in PINS['historical_sources'].items():
        assert sha(HERE.parents[1] / name) == h, name
    for parent, items in PINS['private_inputs'].items():
        folder = runtime / parent
        for tag, digest in items.items():
            assert sha(folder / tag) == digest, tag
    print('Verified eligible bank, neural audit, frozen feature and integrator receipts')


def verify():
    for name, ref in META['files'].items():
        assert sha(HERE / name) == ref['sha256'], name
    for name, h in META['clean100'].items():
        assert sha(HERE.parent / 'clean100' / name) == h, name
    print('Verified', len(META['files']), 'profile files and', len(META['clean100']), 'clean-100 dependencies')


def decision():
    root = Path(os.environ['C2_OUTPUT'])
    for key, expected in PINS['expected'].items():
        x = root / key
        for name, tag in expected.items():
            assert sha(x / name) == tag, (key, name)
        print('Matched', key, len(expected), 'files')


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('action', choices=('verify', 'archive', 'compare'))
    args = cli.parse_args()
    verify()
    if args.action == 'archive':
        archive(Path(os.environ['AIGIS_ROOT']) / 'phase22_2026-12-29/results/profiles')
    elif args.action == 'compare':
        decision()
