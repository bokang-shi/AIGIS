"""Small CPU study of the actual pinned routines plus all role checks, with synthetic outcomes for the fit."""

import os
import tempfile
from pathlib import Path
import numpy as np
import torch
import km_match22 as op

c = op.c


def test():
    folder = Path(os.environ['F5_KM']) / 'materialsA'
    prior = Path(os.environ['F5_FAMILY']) / 'materialsA'
    arrays = c.verify(folder, prior)
    roles = c.issuance(arrays)
    assert len(roles) == 36
    device = torch.device('cpu')
    authors = c.authors(folder, torch, device)
    rng = np.random.default_rng(65432)
    toy = dict(
        x=rng.integers(0, 255, size=(100, 128), dtype=np.uint8),
        drug=rng.integers(0, 100, size=384),
        protein=np.r_[rng.integers(0, 24, size=320), rng.integers(24, 32, size=64)],
        training_label=rng.integers(0, 2, size=320).astype('f'),
    )
    fit = np.arange(320)
    q = np.arange(320, 384)
    matrix = rng.normal(size=(32, 44)).astype('f')
    K = matrix @ matrix.T
    with tempfile.TemporaryDirectory() as work:
        here = Path(work)
        first, h = op.protein(here, op.recipe(), K, device)
        second, j = op.protein(here, op.recipe(), K, device)
        assert h == j and torch.equal(first, second)
        predictions, saved, seconds = op.train(authors, toy, first, fit, q, c.STARTS[0], device, 3, (64, 16))
        c.save(here / 'check.npz', saved)
        with np.load(here / 'check.npz', allow_pickle=False) as z:
            op.reload(z, toy, second, q, predictions, fit, device)
        toy['drug'][q[-11:]] = 0
        altered, _, _ = op.train(authors, toy, second, fit, q, c.STARTS[0], device, 3, (64, 16))
        np.testing.assert_array_equal(predictions[:-11], altered[:-11])
    print('All 36 reference banks, 64 held predictions and 53 unaffected-identity controls passed.')


if __name__ == '__main__':
    torch.set_num_threads(1)
    assert 'F5_REVIEW' not in os.environ and __debug__
    test()
