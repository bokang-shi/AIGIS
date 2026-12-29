"""Small exact tests for conditional likelihood, receiver isolation and restored CPU fits."""

import os
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np
import torch

import density_packet22 as cfg
import density_model22 as model
import density_train22 as engine


def synthetic(n=1700, q=47):
    rng = np.random.default_rng(7220)
    k, z = 123, 52
    d = rng.integers(0, k, n + q)
    t = np.r_[rng.integers(0, z - 7, n), rng.integers(z - 7, z, q)]
    y = rng.integers(0, 2, size=n).astype('f')
    Ks = []
    for size in (k, z):
        x = rng.standard_normal((size, 10))
        x /= np.linalg.norm(x, axis=1)[:, None]
        K = ((1 + x @ x.T) * 0.5).astype('f')
        np.fill_diagonal(K, 1.0 if size == k else cfg.SELF)
        Ks.append(K)
    return SimpleNamespace(d=d, t=t, g=d // 3, y=y, query=np.arange(n, n + q), fit=np.arange(n), fold=0), tuple(Ks)


def check(block, maps):
    raw = cfg.fixed(block, maps)
    copy = SimpleNamespace(**vars(block))
    copy.t = block.t[:-21]
    copy.d = block.d[:-21]
    reduced = cfg.fixed(copy, maps)
    for i in range(2):
        np.testing.assert_array_equal(reduced.query[i], raw.query[i][:-21])
        np.testing.assert_array_equal(reduced.training[i], raw.training[i])
    copy.t = copy.t.copy()
    copy.t[-1] = copy.t[0]
    try:
        cfg.fixed(copy, maps)
    except AssertionError:
        pass
    else:
        raise AssertionError('accepted receptor overlap')
    print('Read-only training basis, omission and single-row isolation passed')
    a = model.data_view(raw)
    torch.manual_seed(99121)
    net = model.Bilinear(*a.shape)
    net.eval()
    pred, rep = net.fit_scores(*a.training, a.d, a.t)
    direct = model.conditional(rep, pred, net.intercept, a.d, a.t, a.positive)
    u, v, q, r = rep
    matrix = u @ v.T + q[:, None] + r[None, :] + net.intercept
    d, t = a.d[a.positive], a.t[a.positive]
    measured = -0.5 * (
        (torch.log_softmax(matrix, 0)[d, t] + np.log(len(u))).mean()
        + (torch.log_softmax(matrix, 1)[d, t] + np.log(len(v))).mean()
    )
    torch.testing.assert_close(direct, measured, atol=1.0e-6, rtol=0.0)
    torch.testing.assert_close(pred, matrix[a.d, a.t], atol=1.0e-6, rtol=1.0e-6)
    direct.backward()
    assert abs(net.intercept.grad.item()) < 1.0e-5
    assert net.targets.grad.norm() > 0 and net.drugs.grad.norm() > 0
    print('Positive-only contrast agrees with exact log probabilities, intercept cancels')
    return a


def interrupted(path, features):
    save = model.write

    def fail(p, values):
        save(p, values)
        if p.suffix == '.resume':
            raise InterruptedError('durable checkpoint')

    model.write = fail
    file = path / 'restart.pt'
    try:
        model.fit(features, 'density', 44, file, 'test', steps=39)
    except InterruptedError:
        pass
    else:
        raise AssertionError('missing durable checkpoint')
    finally:
        model.write = save
    resumed = model.fit(features, 'density', 44, file, 'test', steps=39)
    clean = model.fit(features, 'density', 44, path / 'direct.pt', 'test', steps=39, resume=False)
    for i in range(2):
        np.testing.assert_array_equal(resumed[i], clean[i])
    print('Independent restart and final scores exact')


def main():
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '-1' and 'F5_REVIEW' not in os.environ
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    root = Path(os.environ['F5_FAMILY'])/'materialsA'
    with tempfile.TemporaryDirectory() as area:
        dest = Path(area)
        raw = cfg.setup(root, dest)
        cfg.setup(root, dest)
        replay = engine.inputs_for_shard(dest, root)
        np.testing.assert_array_equal(raw.group, replay.group)
        for i in range(cfg.BLOCKS):
            b = cfg.rows(raw, i)
            copy = SimpleNamespace(**vars(raw))
            ix = raw.group[raw.t[: cfg.TR]] == i
            copy.y = raw.y.copy()
            copy.y[ix] = 1.0 - copy.y[ix]
            np.testing.assert_array_equal(b.y, cfg.rows(copy, i).y)
        print('All 25 assignments and omitted-label perturbations passed')
        block, maps = synthetic()
        q = check(block, maps)
        design = cfg.sha(dest / 'design.json')
        engine.compute(dest / 'fits', block, maps, design, steps=13)
        scores, fields = engine.cell(dest / 'fits', block, design)
        engine.compute(dest / 'fits', block, maps, design, steps=13)
        replay, record = engine.cell(dest / 'fits', block, design)
        np.testing.assert_array_equal(scores, replay)
        assert scores.shape == (2, 3, len(block.query)) and fields == record
        interrupted(dest, q)
        print('Six independent CPU fits and every reload passed')


if __name__ == '__main__':
    main()
