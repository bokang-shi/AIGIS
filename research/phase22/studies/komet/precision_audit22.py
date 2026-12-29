"""Compare portable F5 scoring and public aggregate rows with their signed originals."""

import argparse
import os
import sys
from pathlib import Path

import km_sources22 as cfg


def verify():
    if not __debug__:
        raise RuntimeError('Leave Python assertions enabled.')
    source = cfg.read(cfg.HERE / 'sources.json')
    for key, item in source['files'].items():
        assert cfg.digest(cfg.HERE / key) == item['sha256'], key
    support = Path(os.environ.get('F5_SUPPORT_CODE', cfg.HERE.parent / 'support')).resolve()
    for name, pin in source['support'].items():
        assert cfg.digest(support / name) == pin, name
    sys.path.insert(0, str(support))
    import support_bindings

    support_bindings.verify()
    history = support_bindings.results('guardRepeatA/locked')
    bindings = cfg.read(cfg.HERE / 'decision_checks.json')
    before = cfg.read(history / 'lock.json')
    assert before['out'] == bindings['previous'] == cfg.digest(history / 'choices.npz')
    assert not before['reviewed']
    root = Path(os.environ['F5_KM']).resolve()
    assert root.is_dir() and not any(
        root.is_relative_to(where)
        for where in (
            cfg.HERE.parent,
            support.parent,
            support_bindings.results(''),
            support_bindings.material(''),
            support_bindings.family.results(''),
            support_bindings.family.material(),
        )
    )
    print('Verified receptor omissions, parent repeat and', len(source['files']), 'local source files')
    return root, bindings


def audit(which):
    root, spec = verify()
    if which == 'sources':
        return
    location = root / 'route/locked'
    card = cfg.read(location / 'lock.json')
    assert card['out'] == cfg.digest(location / 'choices.npz') == spec['arrays']
    assert not card['reviewed'] and (card['validation'], card['application']) == (cfg.VALID, cfg.ASSESS)
    for k in ('scores', 'vectors'):
        assert card[k] == spec[k]
    assert len(card['methods']) == 48 and card['primary'] == 'full_rescue_B'
    print('All 48 score vectors and every policy agree. Local lock', cfg.digest(location / 'lock.json'))
    if which == 'scores':
        return
    for file, pin in spec['tables'].items():
        assert cfg.digest(root / file) == pin, file
    print('Recovered', len(spec['tables']), 'aggregate tables byte for byte')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('check', choices=['sources', 'scores', 'tables'])
    audit(parser.parse_args().check)
