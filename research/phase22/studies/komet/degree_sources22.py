"""Verify the training packet and reconstruct the frozen chemical and protein similarities."""

import hashlib
import io
from pathlib import Path

import numpy as np

import km_sources22 as c
import degree_prepare22 as pre

T, V, N = c.TRAIN, c.VALID, c.ASSESS
IMPORT = 'ee8ff71b4103922fd2249a96f411f699d4e11b28376285a8c277bcb071328802'
cweights = (0.54, 0.115, 0.115, 0.115, 0.115)
pweights = (0.55, 0.30, 0.15)


def metadata(base):
    assert c.digest(base / 'inputs.json') == c.MATERIAL
    info = c.read(base / 'inputs.json')
    assert info['training_labels'] == T and not info['extra_outcomes']
    return info


def packet(base, hist):
    info = metadata(base)
    file = base / 'train.npz'
    assert c.digest(file) == info['files']['train.npz']['sha256']
    with np.load(file, allow_pickle=False) as z:
        assert set(z.files) == {'training_label', 'priorities', 'connectivity', 'protein', 'drug'}
        assert all(c.vector(z[k]) == info['example_arrays'][k]['sha256'] for k in z.files)
        d, t, g, y = (z[k] for k in ('drug', 'protein', 'connectivity', 'training_label'))
    assert len(d) == len(t) == len(g) == c.SIZE and len(y) == T and set(np.unique(y)) == {0, 1}
    assert len(np.unique(t[-N:])) == 436 and not np.intersect1d(t[:-N], t[-N:]).size
    assert np.isin(t[T : T + V], t[:T]).sum() == 2767
    assert c.digest(hist / 'transfer.json') == IMPORT
    card = c.read(hist / 'transfer.json')
    assert card['labels'] == 0 and card['source'] == pre.ORIGIN and card['input'] == pre.DATA
    assert card['program'] == c.digest(c.HERE / 'degree_prepare22.py') and card['transfer'] == c.digest(
        hist / 'transfer.npz'
    )
    with np.load(hist / 'transfer.npz', allow_pickle=False) as z:
        assert set(z.files) == set(pre.KEYS)
        p = {k: z[k] for k in pre.KEYS}
    assert card['vectors'] == {k: c.vector(v) for k, v in p.items()}
    # The reciprocal control's independent sign corruption is absent here. Its unaltered
    # support fields are exactly those produced by a zero swap indicator.
    return dict(**p, d=d, t=t, g=g, y=y, first=p['A'][t], second=p['B'][t], exchange=np.zeros(len(t), bool))


def matrix(base, key, info):
    name = key + '.npz'
    rec = info['files'][name]
    assert c.digest(base / name) == rec['sha256']
    n = rec['shape'][0]
    with np.load(base / name, allow_pickle=False) as z:
        if rec['storage'] == 'index16':
            words = z['code'][z['payload']]
        else:
            assert rec['storage'] == 'planes'
            words = z['payload'].T.copy().view('<u4').ravel()
        assert len(words) == rec['elements']
        if rec['mirrored']:
            matrix = np.empty((n, n), '<u4')
            h = 0
            for j in range(n):
                matrix[j, j:] = matrix[j:, j] = words[h : h + n - j]
                h += n - j
            assert h == len(words)
        else:
            matrix = words.reshape(n, n)
        header = z['bits'].tobytes()
    sig = hashlib.sha256(header)
    sig.update(matrix)
    assert sig.hexdigest() == rec['original']
    handle = io.BytesIO(header)
    version = np.lib.format.read_magic(handle)
    assert version in ((1, 0), (2, 0))
    parse = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
    shape, fortran, dtype = parse(handle)
    assert shape == (n, n) and not fortran and dtype.itemsize == 4
    a = matrix.view(dtype).astype('f4', copy=False)
    assert np.isfinite(a).all()
    if key == 'sw':
        s = np.sqrt(a.diagonal().clip(1))
        a /= s[:, None]
        a /= s[None, :]
    np.clip(a, 0, 1, out=a)
    return a


def merged(base, work):
    info = metadata(base)
    chemical = cweights[0] * matrix(base, 'c0', info)
    for j in range(1, 5):
        chemical += cweights[j] * matrix(base, 'c' + str(j), info)
    receptor = sum((w * matrix(base, key, info) for w, key in zip(pweights, ('sw', 'domain', 'seq'), strict=True)))
    receptor = (receptor + receptor.T) * 0.5
    np.fill_diagonal(receptor, 0)
    assert chemical.shape == (4510, 4510) and receptor.shape == (2181, 2181)
    return {key: keep(work, key, x) for key, x in (('chemical', chemical), ('protein', receptor))}


def keep(work, key, x):
    file = Path(work) / (key + '.npy')
    if not file.exists():
        tmp = file.with_suffix('.part')
        with tmp.open('wb') as f:
            np.save(f, x, allow_pickle=False)
        tmp.replace(file)
    witness = load(work, key)
    np.testing.assert_array_equal(witness, x)
    return c.vector(x)


def load(work, key):
    return np.load(Path(work) / (key + '.npy'), mmap_mode='r', allow_pickle=False)
