"""Replay the assisted experiment from archived private residuals."""

import argparse
import os
from pathlib import Path
import shutil
import fuse_train22 as T
import matched_audit22 as prior

c = T.c


def inputs():
    assert __debug__ and 'F5_REVIEW' not in os.environ
    raw = Path(os.environ['F5_KM_ARCHIVE']).resolve() / 'experts'
    here = T.ROOT.resolve()
    assert raw.is_dir() and not here.is_relative_to(raw) and not raw.is_relative_to(here)
    return raw


def install(spec, subset):
    raw = inputs()
    data = T.inputs(bool(set(subset) & T.f.ASSISTED))
    for arm in subset:
        root = raw / 'models' / arm
        target = T.ROOT / 'models' / arm
        assert not target.exists()
        for key, pin in spec['models'][arm].items():
            assert c.digest(root / key) == pin, (key, arm)
        before = c.read(root / 'design.json')
        updated = T.prepare(data, arm)[1]
        for tag in before:
            if tag != 'methods':
                assert before[tag] == updated[tag], (arm, tag)
        for tag, value in before['methods'].items():
            if tag != 'earlier':
                assert value == updated['methods'][tag], (arm, tag)
        record = c.read(root / 'receipt.json')
        assert record['design'] == c.digest(root / 'design.json') and record['product'] == c.digest(
            root / 'corrections.npz'
        )
        assert record['models'] == 2160 and not record['reviewed'] and record['training'] == T.T
        target.mkdir(parents=True)
        c.save(target / 'design.json', updated)
        shutil.copyfile(root / 'corrections.npz', target / 'corrections.npz')
        c.save(
            target / 'receipt.json',
            {**record, 'design': c.digest(target / 'design.json'), 'archived': c.digest(root / 'receipt.json')},
        )
        values, cells = T.loaded(data, arm)
        assert len(values) == len(cells) == 2
        print('Checked', arm, 'and 240 calibration assignments')


def verify(action):
    assert __debug__ and 'F5_REVIEW' not in os.environ
    prior.source()
    for key, record in c.read(c.HERE / 'fusion_sources.json')['files'].items():
        assert c.digest(c.HERE / key) == record['sha256'], key
    spec = c.read(c.HERE / 'fusion_archive.json')
    if action == 'sources':
        return
    if action in ('controls', 'assistance'):
        selected = T.f.BRANCHES[:2] if action == 'controls' else T.f.BRANCHES[2:]
        install(spec, selected)
        return
    import fuse_issue22 as L

    choice = c.read(L.FOLDER / 'lock.json')
    assert choice['parent'] == c.digest(T.a.ROOT / 'locked/lock.json')
    assert choice['out'] == spec['out'] == c.digest(L.FOLDER / 'scores.npz')
    for key in ('scores', 'names', 'vectors', 'primary', 'identity', 'budgets', 'fractions', 'cells'):
        assert choice[key] == spec[key], key
    print('Verified', len(choice['names']), 'predictions and', len(choice['cells']) * 9, 'cell checks')
    if action == 'tables':
        for path, pin in spec['tables'].items():
            assert c.digest(T.ROOT / path) == pin, path
        print('All', len(spec['tables']), 'aggregate tables match')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['sources', 'controls', 'assistance', 'scores', 'tables'])
    with T.a.train.threadpool_limits(1):
        verify(p.parse_args().action)
