"""Recompute the guide's fingerprints and actual peer search on public examples.

Use the release chemistry interpreter with RDKit 2024.03.4 and NumPy.
This reads no training records, makes no predictions and writes no files.
"""

from __future__ import annotations

import json
import runpy

import numpy as np
from rdkit import Chem, DataStructs, rdBase

from check_examples import ROOT, match, matches


def compare(a, b):
    return [((x & y).GetNumOnBits(), (x | y).GetNumOnBits()) for x, y in zip(a, b, strict=True)]


def main():
    match(rdBase.rdkitVersion == '2024.03.4', 'Use the tested release chemistry version')
    fingerprints = runpy.run_path(str(ROOT / 'src/aigis/_molecule.py'))['fingerprints']
    peer = runpy.run_path(str(ROOT / 'research/phase20/joint/context_kernel20.py'))
    a, b = map(fingerprints, ('Oc1ccccc1', 'Cc1ccccc1O'))
    match(compare(a, b) == [(7, 19), (7, 14), (36, 76), (15, 30), (4, 15)], 'phenol example')
    match(list(a[0].GetOnBits()) == [65, 389, 745, 807, 1088, 1199, 1380, 1602, 1750, 1778, 1873], 'phenol bits')
    match(
        list(b[0].GetOnBits())
        == [287, 807, 1057, 1088, 1199, 1380, 1391, 1602, 1607, 1619, 1722, 1750, 1831, 1873, 1999],
        '2-methylphenol bits',
    )

    body = json.loads((ROOT / 'examples/research/library.json').read_bytes())
    smiles = [r['smiles'] for r in body['queries']]
    first = Chem.MolFromSmiles(smiles[0])
    match(
        Chem.MolToSmiles(first) == smiles[0] and first.GetNumHeavyAtoms() == 20 and first.GetNumBonds() == 22,
        'first parent',
    )
    fps = [fingerprints(s) for s in smiles]
    match([f.GetNumOnBits() for f in fps[0]] == [39, 33, 405, 151, 37], 'first fingerprints')
    match(compare(fps[0], fps[1]) == [(38, 42), (33, 34), (400, 418), (151, 163), (36, 39)], 'first contact')
    match(len({Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14] for s in smiles}) == 6, 'distinct connectivity')
    for row, expected in zip(fps, [1.0, 0.936349, 0.657491, 0.716907, 0.330145, 0.142657], strict=True):
        matches(sum(num / den for num, den in compare(fps[0], row)) / 5, expected, 'mean Tanimoto')
    packed = np.frombuffer(
        b''.join(DataStructs.BitVectToBinaryText(f) for row in fps for f in row), dtype=np.uint8
    ).reshape(6, 5, 256)
    # These six checked rows have one different voter each. Keep their original
    # order here. All five similarities to the first row differ, so no tie arises.
    ids = np.arange(6)
    chosen, values = peer['numpy_search'](packed, ids, ids, np.ones(6, dtype=bool))
    match(chosen[0, :5].tolist() == [1, 3, 2, 4, 5] and (chosen[0, 5:] == -1).all(), 'peer nominations')
    for value, expected in zip(
        values[0, :5] @ np.asarray(peer['PRIMARY']), [0.920324, 0.665656, 0.642634, 0.319770, 0.136618], strict=True
    ):
        matches(value, expected, 'primary contact')
    print('Verified fingerprint positions, five molecular views and five nominated peers.')


if __name__ == '__main__':
    main()
