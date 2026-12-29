"""Small deterministic tests of receiver isolation, role integrity, and checkpoint consistency."""

import argparse
from pathlib import Path
import tempfile
from types import SimpleNamespace
import os
import numpy as np

import support_packet22 as cfg
import support_edges22 as edges


def synthetic(seed, n, nq):
    rng = np.random.default_rng(seed)
    nd = 89
    nt = 61
    d = rng.integers(0, nd, n + nq)
    t = np.r_[rng.integers(0, nt - 5, n), rng.integers(nt - 5, nt, nq)]
    g = d // 2
    y = rng.integers(2, size=n).astype('f')
    block = SimpleNamespace(d=d, t=t, g=g, y=y, query=np.arange(n, n + nq), fit=np.arange(n))
    kernel = {}
    for name in (*cfg.NAMES, 'chemical', 'biological', 'semantic'):
        size = nd if name.startswith('c') else nt
        x = rng.random((size, size), dtype=np.float32)
        x = (x + x.T) / 2.0
        np.fill_diagonal(x, 1.0)
        kernel[name] = x
    return block, kernel


def exclusion():
    # Ties at the retrieval boundary and empty evidence sets are deliberate.
    refs = np.array([3, 7, 11, 42, 54, 66, 71, 72, 74])
    scores = np.ones((3, len(refs)), 'f')
    valid = np.ones_like(scores, bool)
    valid[1, :5] = False
    valid[2] = False
    found, observed, top = edges.select(scores, valid, refs)
    assert observed.sum(1).tolist() == [6, 4, 0]
    np.testing.assert_array_equal(found[0], refs[:6])
    np.testing.assert_array_equal(found[1, :4], refs[5:])
    block, kernels = synthetic(556, 1200, 87)
    x = edges.build(block, kernels, 97)
    flip = block.t[0]
    mask = block.t[: len(block.y)] == flip
    assert mask.any()
    donor = block.t == flip
    changed = SimpleNamespace(**vars(block))
    changed.y = block.y.copy()
    changed.y[mask] = 1.0 - changed.y[mask]
    y = edges.build(changed, kernels, 111)
    for field in ('x', 'mask', 'z', 'donors'):
        np.testing.assert_array_equal(getattr(x, field)[donor], getattr(y, field)[donor])
    # Removing all other held rows, or changing aggregation block size, must be immaterial.
    short = SimpleNamespace(d=block.d[:-86], g=block.g[:-86], t=block.t[:-86], y=block.y)
    z = edges.build(short, kernels, 181)
    for field in ('x', 'mask', 'z', 'donors'):
        np.testing.assert_array_equal(getattr(x, field)[:-86], getattr(z, field))
    for i in [0, 1, 100, 1200]:
        dg = x.donors[i]
        live = dg[dg >= 0]
        assert (block.t[live] != block.t[i]).all()
        for j in (0, 1):
            item = dg[j][dg[j] >= 0]
            assert (block.y[item] == 1 - j).all()
        group = dg[:, 0]
        assert (block.g[group[group >= 0]] == block.g[i]).all()
        rest = dg[:, 1:]
        assert (block.g[rest[rest >= 0]] != block.g[i]).all()
        for a, b, k in zip(*np.where(dg >= 0)):
            q = dg[a, b, k]
            keep = (block.t[:1200] != block.t[i]) & (block.d[:1200] == block.d[q])
            np.testing.assert_allclose(
                x.x[i, a, b, k, 19:21], np.log1p(np.bincount((1 - block.y[keep]).astype('i4'), minlength=2)), rtol=1e-6
            )
    print('Passed omission, alias, frequency, ties and chunking', flush=True)


def smoke():
    import torch
    import support_network22 as net

    assert os.environ['CUDA_VISIBLE_DEVICES'] == '-1'
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    block, kernels = synthetic(1201, 1536, 101)
    x = edges.build(block, kernels)
    stats = edges.standards(x, len(block.y))
    edges.standardize(x, stats)
    f = net.data_view(x)
    with tempfile.TemporaryDirectory() as home:
        path = Path(home)
        for method in cfg.OBJECTIVES:
            y, loss, elapsed = net.fit(block, f, method, 13, path / (method + '.pt'), method, epochs=2)
            assert y.shape == (101,) and np.std(y) > 0
            print('reload', method, round(elapsed, 3), loss, flush=True)
        # Simulate a restart just after an optimizer checkpoint.
        save = net.write
        stop_file = path / 'restart.pt'

        def crash(f, values):
            save(f, values)
            if f.suffix == '.resume':
                raise InterruptedError('after a durable optimizer write')

        net.write = crash
        try:
            net.fit(block, f, 'conditional', 17, stop_file, 'restart', epochs=7)
        except InterruptedError:
            pass
        else:
            raise AssertionError('failure was not simulated')
        net.write = save
        resumed, loss1, _ = net.fit(block, f, 'conditional', 17, stop_file, 'restart', epochs=7)
        expected, loss2, _ = net.fit(block, f, 'conditional', 17, path / 'base.pt', 'restart', epochs=7, resume=False)
        np.testing.assert_array_equal(resumed, expected)
        np.testing.assert_array_equal(loss1, loss2)
        print('Restart matched uninterrupted weights by all scores', flush=True)


if __name__ == '__main__':
    options = argparse.ArgumentParser()
    options.add_argument('--torch', action='store_true')
    args = options.parse_args()
    exclusion()
    if args.torch:
        smoke()
