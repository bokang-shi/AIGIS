"""Prove the CPU model save, checkpoint recovery and author call on an artificial toy problem."""

from pathlib import Path
import os, tempfile
import numpy as np
import cpu_match22 as pilot


def test():
    pilot.CPU(1)
    km, c = pilot.fit, pilot.c
    materials = Path(os.environ['F5_KM']) / 'materialsA'
    authors = c.authors(materials, km.torch, pilot.DEVICE)
    rng = np.random.default_rng(65432)
    fake = dict(
        x=rng.integers(0, 255, size=(100, 128), dtype=np.uint8),
        drug=rng.integers(0, 100, size=384),
        protein=np.r_[rng.integers(0, 24, size=320), rng.integers(24, 32, size=64)],
        training_label=rng.integers(0, 2, size=320).astype('f'),
    )
    train = np.arange(320)
    hold = np.arange(320, 384)
    identity = dict(training=len(train), predictions=len(hold), bank='toy')
    z = rng.normal(size=(32, 44)).astype('f')
    packet = z @ z.T
    options = (train, hold, identity, 3, (64, 16))
    spec = km.recipe()
    with tempfile.TemporaryDirectory() as folder:
        output = Path(folder)
        state, axis = km.protein(output, spec, packet, pilot.DEVICE)
        args = (output, authors, fake, state, axis, 'toy', c.STARTS[0], spec, 1)
        expected, saved = pilot.point(*args, test=options)
        numerical, restored = pilot.point(*args, test=options)
        np.testing.assert_array_equal(numerical, expected)
        assert saved == restored and len(numerical) == len(hold)
        assert c.digest(output / 'fits/toy_7931.npz') == saved['model']
        assert c.digest(output / 'fits/toy_7931.json') == saved['receipt']
        assert c.digest(output / 'scores/toy_7931.npz') == saved['scores']
        forecast, _, _ = km.train(authors, fake, state, train, hold, c.STARTS[0], pilot.DEVICE, 3, (64, 16))
        np.testing.assert_array_equal(forecast, expected)
    print('CPU author methods, atomic receipt, replay, recovery, independent refit and all 64 margins agree.')


if __name__ == '__main__':
    test()
