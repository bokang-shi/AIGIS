"""Verify the existing role-checked H margins. Export only the two off-diagonal prediction banks."""

from pathlib import Path
import os
import argparse
import numpy as np
import km_sources22 as c

ORIGIN = 'cc94ea58ed3e7eb0ff66b245e99990d4a58e7f313134634203300560bf725b45'
DATA = '8a9dbe6076c4847102e87540bed3b6b4f50bec289beca820f2b356191615e34a'
KEYS = ('A', 'B', 'A_signals', 'B_signals', 'A_margins', 'B_margins')


def previous(path):
    assert c.digest(path / 'input.json') == ORIGIN and c.digest(path / 'input.npz') == DATA
    card = c.read(path / 'input.json')
    assert not card['review'] and card['labels'] == c.TRAIN and len(card['roles']) == 70 and card['sha256'] == DATA
    with np.load(path / 'input.npz', allow_pickle=False) as z:
        for k in KEYS:
            assert c.vector(z[k]) == card['vectors'][k]
        assert z['y'].shape == (c.TRAIN,)
        a = {k: z[k] for k in KEYS[:4]}
        for name in KEYS[4:]:
            a[name] = np.ascontiguousarray(z[name][:, :5])
    for k in ('A', 'B'):
        assert a[k].shape == (2181,) and set(np.unique(a[k])) == set(range(5))
        assert a[k + '_margins'].shape == (2, 5, 3, c.SIZE)
        assert a[k + '_signals'].shape == (c.SIZE, 4, 5)
    return a


def prepare(src, dest):
    assert __debug__ and 'F5_REVIEW' not in os.environ and not dest.is_relative_to(c.HERE)
    dest.mkdir(exist_ok=True, parents=True)
    a = previous(src)
    blob = dest / 'transfer.npz'
    if not blob.exists():
        tmp = dest / 'transfer.part'
        with tmp.open('wb') as f:
            np.savez_compressed(f, **a)
        tmp.replace(blob)
    with np.load(blob, allow_pickle=False) as z:
        assert set(z.files) == set(KEYS)
        for k, v in a.items():
            np.testing.assert_array_equal(z[k], v)
    fields = {k: c.vector(v) for k, v in a.items()}
    receipt = dict(
        source=ORIGIN, input=DATA, transfer=c.digest(blob), vectors=fields, labels=0, program=c.digest(Path(__file__))
    )
    marker = dest / 'transfer.json'
    if not marker.exists():
        c.save(marker, receipt)
    assert c.read(marker) == receipt
    print('Signed receipt', c.digest(marker), 'bytes', blob.stat().st_size, 'fields', fields)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prior', type=Path, required=True)
    parser.add_argument('--dest', type=Path, required=True)
    opt = parser.parse_args()
    prepare(opt.prior.resolve(), opt.dest.resolve())
