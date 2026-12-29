"""Train, reconstruct, issue, resume and detect corruption on an invented sparse problem."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

import profiles22 as p

p.ROUNDS = 3
p.SELECTED = (1, 3)
p.SEEDS = (62118, 62213)
p.BATCH = 48
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
rng = np.random.default_rng(91613)
profiles = 102
criteria = np.tile([1, 2, 3, 5, 7, 9], 17)
targets = np.concatenate([rng.choice(80, size=count, replace=False) for count in criteria])
data = dict(
    targets=targets,
    ptr=np.r_[0, np.cumsum(criteria)],
    population=np.array([91, 42, 33]),
    nominees=np.array([rng.choice(86, size=64, replace=False) for _ in range(53)]),
    fingerprints=rng.integers(256, size=(profiles + 53, 5, 256), dtype=np.uint8),
)
bank = p.Bank(data, 86)
with TemporaryDirectory() as temp:
    directory = Path(temp) / 'models'
    report = Path(temp) / 'report'
    recovery = Path(temp) / 'recovered'
    for kind in p.KINDS:
        for seed in p.SEEDS:
            code = p.fit(bank, kind, seed, directory)
            assert code == p.fit(bank, kind, seed, directory)
        p.issue(bank, kind, directory, report)
        p.issue(bank, kind, directory, report)
    p.audit(directory, report)
    p.audit(directory, report)
    for seed in p.SEEDS:
        assert p.fit(bank, 'masked', seed, recovery, interrupt=1) is None
        p.fit(bank, 'masked', seed, recovery)
        a = p.previous(directory / f'masked_{seed}.pt')
        b = p.previous(recovery / f'masked_{seed}.pt')
        for x, y in zip(a['networks'], b['networks'], strict=True):
            for k in x:
                torch.testing.assert_close(x[k], y[k], rtol=0.0, atol=0.0)
    p.issue(bank, 'masked', recovery, recovery)
    with np.load(recovery / 'masked.npz') as a, np.load(report / 'masked.npz') as b:
        for key in a.files:
            np.testing.assert_array_equal(a[key], b[key])
        assert not a['score'][~a['supported']].any()
    changed = False
    path = report / 'masked.npz'
    with path.open('ab') as stream:
        stream.write(b'test')
    try:
        p.audit(directory, report)
    except AssertionError:
        changed = True
    assert changed
    print(
        'PASS 10 synthetic fits, all legs, both seeds, resumed model and score identity, idempotence + changed file rejection'
    )
