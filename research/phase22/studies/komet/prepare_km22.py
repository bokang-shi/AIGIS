"""Prepare only training labels, approved F5 features and historical receptor assignments."""

from pathlib import Path
import os
import sys
import json
import shutil
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(os.environ.get('F5_SUPPORT_CODE', HERE.parent / 'support')).resolve()))
import guard_source22 as h

D, cfg = h.D, h.cfg
SOURCE = '72b7a4846934ca32a179ece5675c4f12ca3c9fa2e41cbd03aac1a09af9fc16af'
KERNEL = 'a158db60d1c361443a755ba5f17df6d8c26ef191e3dc99c33494bb468e71b7ad'
N = Path(os.environ['F5_KM']).resolve()
ROOT = N / 'materialsA'


def run():
    assert 'F5_REVIEW' not in os.environ and __debug__
    from precision_audit22 import verify
    from km_sources22 import SIGNATURE

    assert verify()[0] == N
    core = D.binding('core')
    author = Path(os.environ['F5_KOMET_SOURCE'])
    assert cfg.sha(author) == SOURCE
    old_kernel = core / 'komet/original.npz'
    assert cfg.sha(old_kernel) == KERNEL
    fixed = D.check('core', 'komet/protein_inputs.npz')
    with np.load(fixed, allow_pickle=False) as z:
        x = z['x']
        pos = z['ix']
        assert x.shape == (4510, 128) and x.dtype == np.uint8 and x.any(1).all()
    with np.load(old_kernel, allow_pickle=False) as z:
        # The archived training implementation converts this kernel to float32 before the SVD.
        full = z['K'][np.ix_(pos, pos)].astype('f4')
    assert full.shape == (2181, 2181) and np.isfinite(full).all() and np.all(full.diagonal() > 0)
    pack = h.load()
    prior = Path(os.environ['F5_FAMILY']) / 'materialsA'
    assert cfg.sha(prior / 'inputs.json') == cfg.prior.FORMAT
    train = prior / 'train.npz'
    manifest = cfg.load(prior / 'inputs.json')
    assert manifest['training_labels'] == 19375 and not manifest['extra_outcomes']
    assert cfg.sha(train) == manifest['files']['train.npz']['sha256']
    with np.load(train, allow_pickle=False) as z:
        np.testing.assert_array_equal(pack['t'], z['protein'])
        np.testing.assert_array_equal(pack['y'], z['training_label'])
    arrays = dict(x=x, proteins=full, A=pack['A'], B=pack['B'])
    ROOT.mkdir(exist_ok=True)
    raw = ROOT / 'author.py'
    if not raw.exists():
        shutil.copyfile(author, raw)
    assert cfg.sha(raw) == SOURCE
    tab = ROOT / 'assignment.npz'
    if not tab.exists():
        cfg.save(tab, arrays)
    with np.load(tab, allow_pickle=False) as z:
        assert set(z.files) == set(arrays)
        for k, q in arrays.items():
            np.testing.assert_array_equal(z[k], q)
    original = Path(os.environ['F5_SUPPORT']) / 'guardA/input.json'
    original_pin = cfg.sha(original)
    assert cfg.load(h.ROOT / 'input.json')['historical_receipt'] == original_pin
    assert cfg.load(original)['sha256'] == cfg.sha(h.ROOT / 'input.npz')
    info = dict(
        inputs=cfg.prior.FORMAT,
        training=19375,
        ancillary_labels=False,
        training_file=cfg.sha(train),
        source_matrix=KERNEL,
        source_fingerprints=cfg.sha(fixed),
        reference=original_pin,
        layers={k: cfg.sig(v) for k, v in arrays.items()},
        exclusive=['x', 'proteins', 'A', 'B'],
        seeds=[7931, 9141, 9151],
        exponent=-5,
        steps=50,
        files={p.name: dict(bytes=p.stat().st_size, sha256=cfg.sha(p)) for p in (raw, tab)},
    )
    plan = ROOT / 'plan.json'
    if not plan.exists():
        cfg.save(plan, info)
    assert cfg.load(plan) == info and cfg.sha(plan) == SIGNATURE
    print('Preflight', cfg.sha(plan), json.dumps(info['files']), flush=True)


if __name__ == '__main__':
    run()
