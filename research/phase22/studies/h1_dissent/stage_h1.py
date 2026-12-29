"""Rebuild the original contiguous private source directory from two portable code groups."""

import argparse
import json
from pathlib import Path
import hashlib
import shutil

HERE = Path(__file__).resolve().parent
SLATE = HERE.parent / 'h1_slate'


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--slate', type=Path, default=SLATE)
    options = cli.parse_args()
    dest = options.out
    if not __debug__ or dest.exists():
        raise ValueError('Use unoptimised Python and a fresh working location.')
    packet = json.loads((HERE / 'manifest.json').read_bytes())
    base = options.slate / 'manifest.json'
    assert sha(base) == packet['base']
    code = json.loads(base.read_bytes())['code']
    dest.mkdir(exist_ok=False, parents=True)
    expected = {k: (HERE, v) for k, v in packet['program'].items() if k not in ('README.md', 'stage_h1.py')}
    for name in ['paths_h1.py', 'history_h1.py', 'transfer_h1.py', 'assess_h1.py']:
        expected[name] = (options.slate, code[name])
    for name, (root, pin) in expected.items():
        assert name == Path(name).name and sha(root / name) == pin
        shutil.copyfile(root / name, dest / name)
        assert sha(dest / name) == pin
    print('Staged research source', len(expected))


if __name__ == '__main__':
    main()
