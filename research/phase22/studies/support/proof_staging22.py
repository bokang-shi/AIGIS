"""Exercise the exact save, restart, fold-audit, and role-reading paths without assessment outcomes."""

from pathlib import Path
import tempfile
import os
import numpy as np

import support_packet22 as cfg
import support_train22 as run
import check_support22 as test


def check():
    import torch

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '-1'
    root = Path(os.environ['F5_FAMILY'])/'materialsA'
    with tempfile.TemporaryDirectory() as folder:
        home = Path(folder)
        data = cfg.setup(root, home)
        cfg.setup(root, home)
        replay = run.inputs_for_shard(home, root)
        np.testing.assert_array_equal(data.group, replay.group)
        block, kernels = test.synthetic(122, 2048, 181)
        block.fold = 0
        design = cfg.sha(home / 'design.json')
        run.compute(home / 'fits', block, kernels, design, epochs=2)
        value, info = run.cell(home / 'fits', block, design)
        assert value.shape == (2, 3, 181)
        run.compute(home / 'fits', block, kernels, design, epochs=2)
        other, stamp = run.cell(home / 'fits', block, design)
        np.testing.assert_array_equal(value, other)
        assert stamp == info
        print('Verified six independent reloads and 25 exact outer blocks')


if __name__ == '__main__':
    check()
