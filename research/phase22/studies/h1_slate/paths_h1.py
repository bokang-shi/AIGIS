"""Small shared integrity functions for authorized historical H1 artifacts."""

from pathlib import Path
import csv
import hashlib
import json
import os
import sys
import numpy as np

if not __debug__:
    raise RuntimeError('Integrity checks require Python without -O.')

HERE = Path(__file__).resolve().parent
CODE = Path(os.environ.get('STUDY_H1', HERE.parent / 'h1')).resolve()
BASE = Path(os.environ['XXII']) / 'results'
SOURCE = BASE / 'h1'
N = 107869
T = 2637
PROTEINS = 2607
PRIOR = 24.0
HISTORY = '0fdd6016c14b13abc82d5cb36fefad7d93fe46a2eccd6638504d680a408e72b7'
MODULES = {
    'sibling22.py': 'd3018571dacb9beb4fe32291d54f175fe15b7b651ffa2a7e3bb27dbc3847f25f',
    'rare22.py': '7278f713a72b475be0e4542af4635e265e7a0481bb546902e720dfc07638d028',
    'lists22.py': 'e73a7027c29bd3a42cdf4da93694aab67cd3440703d8747796a2d5c93a173021',
    'assays22.py': 'd5435d19bf0595670e07db5fee49df1a1a44e4c4e3942942e7691666fa3b145b',
}


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def sig(x):
    return hashlib.sha256(memoryview(np.ascontiguousarray(x))).hexdigest()


def pin(path, digest):
    if sha(path) != digest:
        raise ValueError('Unexpected content in ' + path.name)
    return path


def checked(path, digest):
    return json.loads(pin(path, digest).read_bytes())


def tab(path, rows):
    with path.open('x', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, list(rows[0]), delimiter='\t', lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def write(path, record):
    with path.open('x', encoding='utf8', newline='\n') as f:
        json.dump(record, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n')


for key, value in MODULES.items():
    pin(CODE / key, value)
sys.path.insert(0, str(CODE))
import sibling22 as s
import rare22 as rare
import lists22 as lists
import assays22 as assays

for module in [s, rare, lists, assays]:
    assert Path(module.__file__).resolve().parent == CODE
assert (s.N, s.T) == (N, T)
