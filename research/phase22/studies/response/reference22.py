"""Independent development grader. Create a cell index only after forecast design."""
import os
import json
from pathlib import Path
import hashlib
import numpy as np

import assess20 as ev
from assess20 import old

ROOT = Path(os.environ['XXII']) / 'results' / 'response'
PREV = Path(os.environ['XX']) / 'response/progression_a'
HERE = Path(__file__).resolve().parent
SHAPE = (573, 2607)
SEEDS = (731921,832367,901213)


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x, dtype='<f4').tobytes()).hexdigest()


def reference(a, q):
    card = old.read(PREV/'review_3/review.json')['info']
    assert digest(q) == card['approved']
    prior = {}
    paths = {}
    for name in ('choice', 'paired', 'separate', 'binary'):
        x = np.zeros(SHAPE, dtype='d')
        for seed in SEEDS:
            parent = PREV/f'{name}_{seed}'
            p = parent/'fit.json'
            assert old.sha(p) == card['cards'][parent.name]
            details = old.read(p)
            raw = parent/'margin.npy'
            assert not details['outcomes'] and old.sha(raw) == details['output']
            x += np.load(raw, allow_pickle=False)
            paths[parent.name] = old.sha(p)
        prior[name] = x / len(SEEDS)
    values = []
    for seed in SEEDS:
        x, _, sig = old.load_model('moleculeV', seed, q)
        values.append(x[:, 2].copy())
        paths[f'moleculeV_{seed}'] = sig
    prior['moleculeV'] = np.mean(values, axis=0, dtype='f')
    for key, x in prior.items():
        assert digest(x) == card['margins'][key], key
    return prior, paths


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    a, q, earlier, ext = old.load_inputs()
    i, j = a['i'], a['j']
    assert len(i) == int(((a['y'] & 6) != 0).sum()) and len(i) >= 9314
    h = HERE/'grade_cells.npz'
    np.savez_compressed(h, i=i.astype('<i4'), j=j.astype('<i4'))
    print('GRADE', len(i), old.sha(h), flush=True)
    prior, paths = reference(a, q)
    dest = ROOT/'reference.npz'
    np.savez_compressed(dest, **prior)
    (ROOT/'history.json').write_text(json.dumps(dict(cells=old.sha(h), predictions=old.sha(dest),
                grading=old.DIAGNOSTIC, history=paths), sort_keys=True, indent=1)+'\n')
    print('ATTESTED', list(prior), digest(q), old.sha(dest), flush=True)


if __name__ == '__main__':
    main()
