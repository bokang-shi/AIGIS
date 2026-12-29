"""Reconstruct the private matched-bank packet and verify exact numerical payloads."""

import argparse
import os
from pathlib import Path
import shutil
import km_sources22 as c
import precision_audit22 as earlier

INDEX = c.HERE / 'matched_archive.json'
SOURCE = c.HERE / 'matched_sources.json'
TEMPLATES = ('specific', 'ranking', 'komet')


def source():
    assert __debug__
    for name, record in c.read(SOURCE)['files'].items():
        assert c.digest(c.HERE / name) == record['sha256'], name
    return earlier.verify()[0]


def attach(root, raw, pack, template, spec):
    import controls_km22 as operator

    data = raw / 'calibrationA' / template
    expected = spec['calibration'][template]
    for file, pin in expected.items():
        assert c.digest(data / file) == pin, file
    output = root / 'calibrationA' / template
    assert not output.exists()
    old = c.read(data / 'design.json')
    current = operator.key(pack, template)[1]
    assert old['scores'] == current['scores'] and old['branch'] == current['branch'] == template
    if template == 'komet':
        assert old['evidence'] == current['evidence']
    else:
        assert old['evidence'] == c.read(operator.h.ROOT / 'input.json')['historical_receipt']
    proof = c.read(data / 'receipt.json')
    assert proof['inputs'] == expected['design.json'] and proof['sha256'] == expected['corrections.npz']
    assert not proof['reviewed'] and proof['models'] == 2160
    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(data / 'corrections.npz', output / 'corrections.npz')
    c.save(output / 'design.json', current)
    c.save(
        output / 'receipt.json',
        {**proof, 'inputs': c.digest(output / 'design.json'), 'archived': expected['receipt.json']},
    )
    assert len(operator.verified(pack, template)) == 10
    print('Restored', template, 'and verified all 240 calibration assignments')


def restore(root, spec, parts):
    assert 'F5_REVIEW' not in os.environ
    raw = Path(os.environ['F5_KM_ARCHIVE']).resolve()
    assert raw.is_dir() and not root.is_relative_to(raw) and not raw.is_relative_to(root)
    import controls_km22 as operator

    pack = operator.previous()[0]
    if 'komet' in parts:
        for kind in ('pilot', 'completed', 'cpu'):
            target = root / kind
            assert not target.exists()
            for name, pin in spec['forecasts'][kind].items():
                assert c.digest(raw / kind / name) == pin, name
            target.mkdir(exist_ok=False)
            for name, pin in spec['forecasts'][kind].items():
                shutil.copyfile(raw / kind / name, target / name)
                assert c.digest(target / name) == pin
        import margins_km22 as link

        link.check(True)
        link.check(False)
    for key in parts:
        attach(root, raw, pack, key, spec)


def run(action):
    root = source()
    spec = c.read(INDEX)
    if action == 'sources':
        return
    if action in ('aigis', 'komet'):
        restore(root, spec, TEMPLATES[:2] if action == 'aigis' else ('komet',))
        return
    card = c.read(root / 'locked/lock.json')
    assert not card['reviewed'] and card['application'] == c.ASSESS
    assert card['out'] == spec['arrays'] == c.digest(root / 'locked/choices.npz')
    for key in ('vectors', 'scores', 'controls', 'primary'):
        assert card[key] == spec[key]
    print(
        'Verified', len(card['methods']), 'score vectors and policies. Local seal', c.digest(root / 'locked/lock.json')
    )
    if action in ('transfer', 'tables'):
        following = c.read(root / 'transfer/locked/lock.json')
        assert not following['reviewed'] and following['parent'] == c.digest(root / 'locked/lock.json')
        assert following['out'] == c.digest(root / 'transfer/locked/scores.npz')
        for k, v in spec['transfer'].items():
            assert following[k] == v, k
        print('Verified', len(following['methods']), 'support assignments and decisions')
    if action == 'tables':
        for name, pin in spec['tables'].items():
            assert c.digest(root / name) == pin, name
        print('All', len(spec['tables']), 'matched tables agree')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['sources', 'aigis', 'komet', 'scores', 'transfer', 'tables'])
    run(p.parse_args().action)
