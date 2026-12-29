"""Pinned, private-root replay of graph, path, swap, molecular omission and consensus controls."""

from pathlib import Path
import argparse, os, shutil
import km_sources22 as c


def roots():
    assert __debug__ and 'F5_REVIEW' not in os.environ
    source = Path(os.environ['F5_KM_ARCHIVE']).resolve()
    root = Path(os.environ['F5_KM']).resolve()
    assert source.exists() and root.exists() and source != root and not root.is_relative_to(c.HERE)
    assert not source.is_relative_to(root) and not root.is_relative_to(source)
    return source, root


def inspect():
    spec = c.read(c.HERE / 'graph_archive.json')
    files = c.read(c.HERE / 'graph_sources.json')['files']
    for name, entry in files.items():
        assert c.digest(c.HERE / name) == entry['sha256'], name
    return spec


def restore():
    packet = inspect()
    src, dst = roots()
    for section, files in packet['inputs'].items():
        for key, pin in files.items():
            path = src / section / key
            assert c.digest(path) == pin, key
            if section not in ('degreeA', 'degreePathA', 'pilotGPU'):
                continue
            target = dst / section / key
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
            assert c.digest(target) == pin
    print('Input receipts and raw scores verified. The forecasts still require a separate validation lock.')


def verify(part, tables):
    spec = inspect()
    src, dst = roots()
    if part is None:
        keys = spec['decisions']
    else:
        keys = [part]
    for key in keys:
        info = spec['decisions'][key]
        loc = dst / info['path']
        stamp = c.read(loc / 'lock.json')
        assert not stamp['reviewed'] and stamp['names'] == info['names']
        assert (
            c.digest(loc / 'scores.npz')
            == info['archive']
            == stamp.get('out', stamp.get('encoded', stamp.get('archive')))
        )
        for attr, pin in info['controls'].items():
            assert stamp[attr] == pin, (key, attr)
        print(key, len(stamp['names']), 'forecast vectors, thresholds and calls passed', c.digest(loc / 'lock.json'))
    if tables:
        for name, pin in spec['tables'].items():
            assert c.digest(dst / name) == pin, name
        print(len(spec['tables']), 'aggregate tables agree')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['sources', 'install', 'scores', 'tables'])
    parser.add_argument('--section', choices=['degree', 'paths', 'cold', 'swap', 'consensus'])
    args = parser.parse_args()
    if args.action == 'sources':
        inspect()
    elif args.action == 'install':
        restore()
    else:
        verify(args.section, args.action == 'tables')
