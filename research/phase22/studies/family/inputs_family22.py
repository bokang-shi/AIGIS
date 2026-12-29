"""Construct an exact compact transfer. Only training rows retain report labels."""

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
from family_bindings import BASE_CODE, material
DEST = material('materialsA')
SOURCE = BASE_CODE
sys.path.insert(0, str(SOURCE))
from f5_data import ALL, PINNED, TE, TR, VA, array_digest, check, digest, packet

NAMES = ('c0', 'c1', 'c2', 'c3', 'c4', 'sw', 'lang', 'bert', 'local', 'domain', 'tetra', 'seq')
SEEDS = (450613, 560219, 789113)


def save(path, values):
    if not path.exists():
        temp = path.with_suffix('.partial')
        with temp.open('wb') as out:
            np.savez_compressed(out, **values)
        temp.replace(path)
    with np.load(path, allow_pickle=False) as z:
        assert set(z.files) == set(values)
        for k, v in values.items():
            assert v.dtype == z[k].dtype and v.shape == z[k].shape
            assert array_digest(v) == array_digest(z[k])
    return dict(bytes=path.stat().st_size, sha256=digest(path))


def roles():
    d, t, g, y = packet()
    assert y.shape == (TR,) and len(d) == len(t) == len(g) == ALL and len(d[-TE:]) == TE
    assert len(np.unique(t[:TR])) == 1744 and len(np.unique(t[-TE:])) == 436
    with np.load(check('core', 'protein.npz'), allow_pickle=False) as z:
        sequences = z['seq']
    assert len(np.unique(sequences)) == 2181
    # Replace sequences by deterministic assignment keys. Neither raw
    # structures nor calibration or public application labels are sent.
    priorities = np.array(
        [
            [
                int.from_bytes(hashlib.sha256((str(seed) + '|' + seq).encode()).digest()[:8], 'little')
                for seq in sequences
            ]
            for seed in SEEDS
        ],
        dtype='u8',
    )
    assert all(len(np.unique(v)) == 2181 for v in priorities)
    return dict(drug=d, protein=t, connectivity=g, training_label=y, priorities=priorities)


def packed(key):
    file = check('core', 'grams/protein/' + key + '.npy')
    original = np.load(file, mmap_mode='r', allow_pickle=False)
    assert original.flags.c_contiguous and original.shape[0] == original.shape[1] and original.itemsize == 4
    n = len(original)
    assert n == (4510 if key.startswith('c') else 2181)
    with file.open('rb') as f:
        header = np.frombuffer(f.read(original.offset), dtype='u1').copy()
    matrix = original.view('<u4')
    mirrored = bool(np.array_equal(matrix, matrix.T))
    if mirrored:
        words = np.empty(n * (n + 1) // 2, dtype='<u4')
        first = 0
        for i in range(n):
            words[first : first + n - i] = matrix[i, i:]
            first += n - i
        assert first == words.size
    else:
        words = matrix.ravel()
    values = np.unique(words)
    card = {'bits': header}
    if len(values) < 65536:
        index = np.searchsorted(values, words).astype('<u2')
        assert np.array_equal(values[index], words)
        card.update(code=values, payload=index)
        storage = 'index16'
    else:
        card.update(payload=words.view('u1').reshape(-1, 4).T.copy())
        storage = 'planes'
    dependency = dict(
        shape=list(matrix.shape), storage=storage, mirrored=mirrored, original=digest(file), elements=words.size
    )
    assert dependency['original'] == PINNED['core']['grams/protein/' + key + '.npy']['sha256']
    return card, dependency


def restored(z, card):
    n = card['shape'][0]
    if card['storage'] == 'index16':
        words = z['code'][z['payload']]
    else:
        assert card['storage'] == 'planes'
        words = z['payload'].T.copy().view('<u4').ravel()
    assert len(words) == card['elements']
    if card['mirrored']:
        matrix = np.empty((n, n), '<u4')
        cursor = 0
        for i in range(n):
            matrix[i, i:] = matrix[i:, i] = words[cursor : cursor + n - i]
            cursor += n - i
        assert cursor == len(words)
    else:
        matrix = words.reshape(n, n)
    return z['bits'], matrix


def create():
    assert __debug__ and "F5_REVIEW" not in os.environ
    DEST.mkdir(exist_ok=True, parents=True)
    files = {}
    payload = roles()
    files['train.npz'] = save(DEST / 'train.npz', payload)
    fields = {k: dict(shape=list(v.shape), sha256=array_digest(v)) for k, v in payload.items()}
    for key in NAMES:
        data, meta = packed(key)
        target = DEST / (key + '.npz')
        info = save(target, data)
        with np.load(target, allow_pickle=False) as z:
            header, matrix = restored(z, meta)
            h = hashlib.sha256(header)
            h.update(matrix)
            assert h.hexdigest() == meta['original']
        del matrix, data
        files[target.name] = {**info, **meta}
        print(key, meta['mirrored'], meta['storage'], info['bytes'], flush=True)
    record = dict(
        source=digest(Path(__file__)),
        basis=digest(SOURCE / 'materials.json'),
        packet=PINNED['core']['protein.npz']['sha256'],
        records=TR,
        validation=VA,
        application=TE,
        training_labels=TR,
        extra_outcomes=False,
        example_arrays=fields,
        seeds=list(SEEDS),
        kernels=list(NAMES),
        files=files,
    )
    path = DEST / 'inputs.json'
    if path.exists():
        assert json.loads(path.read_bytes()) == json.loads(json.dumps(record))
    else:
        path.write_text(json.dumps(record, indent=1, sort_keys=True) + '\n', encoding='utf8', newline='\n')
    print('total', sum(v['bytes'] for v in files.values()), digest(path), flush=True)


if __name__ == '__main__':
    create()
