"""Replicate the training-only penalty pilot in DENSITY.md, without loading validation outcomes."""

import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import numpy as np
import torch

import density_packet22 as cfg
import density_model22 as model


def main():
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '-1' and 'F5_REVIEW' not in os.environ
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    root = Path(os.environ['F5_FAMILY']) / 'materialsA'
    raw = cfg.packet(root)
    b = cfg.rows(raw, 0)
    rng = np.random.default_rng(7701)
    take = np.sort(rng.choice(len(b.y), 2900, replace=False))
    assert (b.query[:775] < cfg.TR).all()
    ids = np.r_[take, np.arange(len(b.y), len(b.y) + 775)]
    fields = SimpleNamespace(d=b.d[ids], t=b.t[ids], y=b.y[take])
    view = cfg.fixed(fields, cfg.kernels())
    data = model.data_view(view)
    assert data.shape == (1955, 1199)
    y = raw.y[b.query[:775]]
    with tempfile.TemporaryDirectory() as area:
        for i, (drop, coef) in enumerate(((0.20, 0.36), (0.35, 4.0), (0.30, 16.0))):
            model.DROP, model.PENALTY = drop, coef
            for method in cfg.OBJECTIVES:
                file = Path(area) / (method + str(i) + '.pt')
                x, trace, elapsed = model.fit(data, method, 14711, file, method)
                # Print the original strict comparison and the number of exactly tied pairs.
                u, v = x[y == 1, None], x[y == 0]
                auc = float(np.mean(u > v))
                print('ties', int(np.sum(u == v)))
                print(
                    'training-only',
                    method,
                    drop,
                    coef,
                    'AUROC',
                    round(auc, 6),
                    'final_loss',
                    round(trace[-1][1], 6),
                    flush=True,
                )


if __name__ == '__main__':
    main()
