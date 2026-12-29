"""Run a scheduled Komet fit from the signed, training-only F5 packets."""

from argparse import ArgumentParser
from pathlib import Path
import os
import shutil
import km_sources22 as c


def export(home, output, completed):
    keys = ['design.json', 'protein.json']
    if completed:
        keys.extend(['completed.json', 'completed.npz'])
        target = output / 'completed'
    else:
        keys.extend(['pilot.json', 'pilot.npz'])
        keys.extend('fits/' + q + '_' + str(c.STARTS[0]) + '.json' for q in c.NUCLEUS)
        target = output / 'pilot'
    planned = {f: c.digest(home / f) for f in keys}
    target.mkdir(exist_ok=True)
    for name in keys:
        destination = target / Path(name).name
        if not destination.exists():
            temp = destination.with_suffix(destination.suffix + '.part')
            assert not temp.is_symlink()
            shutil.copyfile(home / name, temp)
            assert c.digest(temp) == planned[name]
            temp.replace(destination)
        assert c.digest(destination) == planned[name]
    return target


def main(action):
    if not __debug__ or 'F5_REVIEW' in os.environ:
        raise RuntimeError('Only training material is permitted. Keep assertions enabled.')
    root = Path(os.environ['F5_KM']).resolve()
    earlier = Path(os.environ['F5_FAMILY']).resolve()
    home = Path(os.environ['F5_KM_FITS']).resolve()
    assert not root.is_relative_to(c.HERE.parent) and not home.is_relative_to(c.HERE.parent)
    assert not home.is_relative_to(earlier) and not home.is_relative_to(root)
    assert not root.is_relative_to(earlier) and not root.is_relative_to(home)
    packets = (root / 'materialsA', earlier / 'materialsA')
    arrays = c.verify(*packets)
    roles = c.issuance(arrays)
    assert len(roles) == 36
    if action == 'verify':
        print('Training inputs verified for', len(roles), 'reference sets')
        return
    if action in ('pilot', 'complete'):
        import km_match22 as op

        home.mkdir(exist_ok=True, parents=True)
        if action == 'complete':
            first = c.read(home / 'pilot.json')
            assert first['design'] == c.digest(home / 'design.json')
            assert first['product'] == c.digest(home / 'pilot.npz')
        op.run(*packets, home, action == 'pilot')
    target = export(home, root, False)
    if action in ('complete', 'export'):
        target = export(home, root, True)
    print('Wrote verified packet', target.name)


if __name__ == '__main__':
    ap = ArgumentParser()
    ap.add_argument('action', choices=['verify', 'pilot', 'complete', 'export'])
    main(ap.parse_args().action)
