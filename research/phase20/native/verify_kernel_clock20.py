"""Verify the public Linux CPU timings and fingerprints without private chemistry."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PIN = 'f5e51a6e4c06ac8f53d87572154077c5669025c6f71df13cd6575f8e687b3369'


def digest(path):
    return hashlib.sha256((ROOT/path).read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def run():
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    path = 'evidence/kernel_clock.json'
    assert digest(path) == PIN
    data = json.loads((ROOT/path).read_text('utf-8'))
    assert data['labels'] is False and data['tests'] == 6*9*41
    assert data['hardware'] == 'Linux CPU' and data['threads'] == 10
    for key, name in [('base','chemical_live20.py'), ('fast','kernel_resident20.py'),
                      ('script','kernel_clock20.py'), ('kernel','kernel_product20.cpp'),
                      ('source','evidence/kernel_live.json')]:
        assert digest(name) == data[key], key
    plain, resident = [data['modes'][k] for k in ('plain','resident')]
    for key in ('first','authorized','cases','clearance','receipt'):
        assert plain[key] == resident[key], key
    assert len(plain['first']) == 12
    assert plain['bytes_held'] == 0 and resident['bytes_held'] == 2414401854
    for record in (plain,resident):
        assert record['peak_mib'] >= record['bytes_held'] / 1048576
        assert abs(record['startup']+record['model_setup']+record['trials']['first']['seconds']
                   -record['cold']) < 1e-6
        for key, n, good in [('first',22,14), ('single',1,1), ('reverse',22,14),
                             ('duplicate',44,28), ('warm',22,14)]:
            t = record['trials'][key]
            assert (t['number'],t['approved'],t['fields']) == (n,good,12)
            assert abs(t['seconds']-t['chemistry']-t['ranking']) < 1e-6
            if key != 'first':
                assert record['cases'][key] == good*630
    print('Matched controls and outputs on both workers.')
    for k in ('single','warm','reverse','duplicate'):
        p, r = (v['trials'][k]['seconds'] for v in (plain,resident))
        print(f'{k:10s} {p:7.3f} s to {r:7.3f} s  {p/r:.2f}x')


if __name__ == '__main__':
    run()
