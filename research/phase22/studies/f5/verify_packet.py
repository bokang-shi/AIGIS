"""Verify the public replay source with Python 3.11 and the standard library."""

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def check(root, entries):
    for name, card in entries.items():
        file = (root / name).resolve(strict=True)
        if not file.is_relative_to(root) or file.stat().st_size != card['bytes'] or sha(file) != card['sha256']:
            raise ValueError('Digest or size mismatch in ' + name)
    print('Verified', len(entries), 'file digests')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, help='Optional public F5 evidence folder')
    args = parser.parse_args()
    proof = json.loads((HERE / 'verification.json').read_bytes())
    check(HERE, proof['source'])
    if args.reference:
        record = json.loads((HERE / 'materials.json').read_bytes())
        check(args.reference.resolve(strict=True), record['optional']['reference'])
