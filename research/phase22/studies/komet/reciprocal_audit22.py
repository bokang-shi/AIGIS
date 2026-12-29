"""Reproduce the crossed-receptor calibration without private per-example data in the checkout."""

from pathlib import Path
import argparse
import os
import shutil

import reciprocal_train22 as t
import precision_audit22 as base

c = t.c


def install(spec):
    assert 'F5_REVIEW' not in os.environ
    raw = Path(os.environ['F5_KM_ARCHIVE']).resolve() / 'reciprocal'
    assert not t.ROOT.exists() and not t.ROOT.is_relative_to(raw) and not raw.is_relative_to(t.ROOT)
    for k, pin in spec['fitted'].items():
        assert pin == c.digest(raw / k), k
    old = c.read(raw / 'design.json')
    here = t.source()
    # The replay binds its own copy of the earlier guard input manifest.
    assert old['raw'] == here['raw'] and old['training'] == here['training'] == 19375
    for k in here:
        if k != 'inputs':
            assert old[k] == here[k], k
    receipt = c.read(raw / 'receipt.json')
    assert not old['reviewed'] and not receipt['reviewed']
    assert receipt['header'] == c.digest(raw / 'design.json') and receipt['product'] == c.digest(
        raw / 'predictions.npz'
    )
    t.ROOT.mkdir()
    c.save(t.ROOT / 'design.json', here)
    shutil.copyfile(raw / 'predictions.npz', t.ROOT / 'predictions.npz')
    c.save(
        t.ROOT / 'receipt.json',
        {**receipt, 'header': c.digest(t.ROOT / 'design.json'), 'archived': c.digest(raw / 'receipt.json')},
    )
    assert len(t.verified()) == 9
    print('Verified all 400 contexts, 375 model records and nine score vectors')


def verify(action):
    assert __debug__ and 'F5_REVIEW' not in os.environ
    base.verify()
    for relative, tag in c.read(c.HERE / 'reciprocal_sources.json')['files'].items():
        assert c.digest(c.HERE / relative) == tag['sha256'], relative
    spec = c.read(c.HERE / 'reciprocal_archive.json')
    if action == 'sources':
        return
    if action == 'install':
        return install(spec)
    import reciprocal_issue22 as L

    receipt = c.read(L.LOCATION / 'lock.json')
    assert receipt['out'] == spec['out'] == c.digest(L.LOCATION / 'scores.npz')
    for k in ('primary', 'pairs', 'vectors', 'scores', 'names', 'identity'):
        assert receipt[k] == spec[k], k
    print('All', len(receipt['names']), 'forecasts and eligibility rules matched')
    if action == 'tables':
        for k, pin in spec['tables'].items():
            assert c.digest(t.ROOT / k) == pin, k
        print('Verified', len(spec['tables']), 'comparison tables')


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('action', choices=['sources', 'install', 'scores', 'tables'])
    with t.f.shared.train.threadpool_limits(1):
        verify(cli.parse_args().action)
