"""Bind the two supplemental F5 deletion studies to the portable support archive."""

import argparse
import os
import shutil

import support_bindings as base
import locks_guard22 as guard
import locks_repeat22 as repeat

cfg, h = guard.cfg, guard.h
bindings = base.HERE / 'guard_archive.json'
NAMES = ('guardA', 'guardRepeatA')


def source_controls():
    base.compare()
    index = cfg.load(bindings)
    for key, study in index.items():
        assert key in NAMES
        assert base.results(key) == (h.ROOT if key == 'guardA' else repeat.fit.ROOT)
        for rel, pin in study['files'].items():
            assert cfg.sha(base.material(key) / rel) == pin
    return index


def bind(directory, source, digest):
    raw = cfg.load(source)
    assert source.name == 'receipt.json'
    body = {**raw}
    body['source' if directory.name == 'guardA' else 'witness'] = digest
    body['historical_receipt'] = cfg.sha(source)
    cfg.save(directory / 'receipt.json', body)


def transfer(folder, name):
    source = base.material(folder.name) / name
    out = folder / name
    assert not out.exists()
    shutil.copyfile(source, out)
    assert cfg.sha(out) == cfg.sha(source)


def archive():
    assert 'F5_REVIEW' not in os.environ
    source_controls()
    for key in NAMES:
        location = base.results(key)
        if location.exists():
            raise FileExistsError('Select a fresh, protected replay location for ' + key)
    target = h.ROOT
    target.mkdir(parents=True, exist_ok=False)
    transfer(target, 'input.npz')
    old = base.material('guardA') / 'input.json'
    identity = cfg.load(old)
    cfg.save(target / 'input.json', {**identity, 'sources': h.sources(), 'historical_receipt': cfg.sha(old)})
    h.load()
    transfer(target, 'models.npz')
    bind(target, base.material('guardA') / 'receipt.json', guard.train.source())
    guard.train.verified()
    rep = repeat.fit.ROOT
    rep.mkdir(parents=True, exist_ok=False)
    transfer(rep, 'models.npz')
    bind(rep, base.material('guardRepeatA') / 'receipt.json', repeat.fit.source())
    repeat.fit.verified()
    print('Verified archived support matrices, seed and fold identities, and margins from 4,800 fitted corrections.')


def compare():
    base.compare()
    index = cfg.load(bindings)
    for key in NAMES:
        folder = base.results(key)
        record = index[key]
        for name, pin in record['files'].items():
            if name.endswith('.npz'):
                assert cfg.sha(folder / name) == pin, name
        current = cfg.load(folder / 'locked/lock.json')
        assert current['vectors'] == record['vectors'] and current['scores'] == record['scores']
        assert current['out'] == cfg.sha(folder / 'locked/choices.npz') == record['payload']
        print('Verified', key, 'scores, thresholds and decisions', cfg.sha(folder / 'locked/lock.json'))


def tables():
    compare()
    index = cfg.load(bindings)
    for key in NAMES:
        folder = base.results(key)
        for relative, pin in index[key]['tables'].items():
            assert cfg.sha(folder / relative) == pin, relative
        print('Recovered', key, len(index[key]['tables']), 'tables')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    commands = {'archive': archive, 'compare': compare, 'tables': tables}
    parser.add_argument('action', choices=tuple(commands))
    commands[parser.parse_args().action]()
