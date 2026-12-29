"""Private input bindings and array checks for the held-protein development study."""

import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MATERIALS = json.loads((HERE / 'materials.json').read_bytes())
PINNED = {**MATERIALS['required'], **MATERIALS['optional']}
TR, VA, TE = 19375, 2768, 5340
ALL = TR + VA + TE
SEEDS = (14711, 19819, 79031)
BUDGET = 1629


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def array_digest(data):
    return hashlib.sha256(np.ascontiguousarray(data)).hexdigest()


def source_digests():
    names = [
        'f5.py',
        'f5_data.py',
        'f5_witness.py',
        'f5_project.py',
        'f5_channel.py',
        'f5_models.py',
        'f5_review.py',
        'materials.json',
    ]
    return {n: digest(HERE / n) for n in names}


def log(*items):
    print(*items, flush=True)


def binding(group):
    var = 'F5_' + group.upper()
    if not os.environ.get(var):
        raise ValueError(f'Set {var} to the private {group} directory')
    return Path(os.environ[var]).resolve(strict=True)


def check(group, name):
    origin = PINNED[group][name]
    path = binding(group) / name
    if 'bytes' in origin:
        require(path.stat().st_size == origin['bytes'], f'Unexpected size for {group}/{name}')
    require(digest(path) == origin['sha256'], f'Unexpected digest for {group}/{name}')
    return path


def verify_inputs():
    verified = {}
    for group in ('core', 'history', 'cache'):
        if group == 'cache' and not os.environ.get('F5_CACHE'):
            continue
        for name, card in PINNED[group].items():
            check(group, name)
            verified[group + '/' + name] = card['sha256']
    return verified


def packet():
    with np.load(check('core', 'protein.npz'), allow_pickle=False) as z:
        require(int(z['tr']) == TR and int(z['nv']) == VA and len(z['y']) == TR + VA, 'training and validation counts')
        d = z['drug'].astype('i4')
        t = z['t'].astype('i4')
        y = z['y'][:TR].astype(np.float32)
        g = np.unique(z['connect'], return_inverse=True)[1].ravel()[d].astype('i4')
    require(len(d) == len(t) == ALL and set(np.unique(y)) == {0.0, 1.0}, 'split shape')
    require(not np.intersect1d(t[:TR], t[-TE:]).size, 'scored protein entered training')
    require(np.isin(t[TR : TR + VA], t[:TR]).sum() == 2767, 'unexpected validation overlap')
    return d, t, g, y


def validation():
    with np.load(check('core', 'protein.npz'), allow_pickle=False) as z:
        return z['y'][TR:].astype('d')


def save_json(path, record):
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(record, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n')


def save_rows(path, rows):
    with path.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter='\t', lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def feature_bank(name, build):
    """Use an explicit pinned matrix cache or regenerate from chemistry and protein kernels."""
    card = PINNED['cache'][name]
    if os.environ.get('F5_CACHE'):
        with np.load(check('cache', name), allow_pickle=False) as z:
            values, names = z['X'], z['features']
            if 'index' in z:
                require(int(z['size']) == TR and np.array_equal(z['index'], np.arange(ALL)), 'row ordering')
    else:
        values, names = build()
    require(list(values.shape) == card['shape'] and values.dtype == np.dtype('float32'), 'feature shape or dtype')
    require(np.isfinite(values).all() and len(names) == len(np.unique(names)) == values.shape[1], 'invalid feature set')
    require(array_digest(names) == card['names_sha256'], 'feature name or order drift')
    tag = array_digest(values)
    log(name, values.shape, 'matches original', tag == card['fields_sha256'])
    return values, names.tolist(), tag


def pack(fields):
    return np.column_stack(list(fields.values())).astype('f'), np.array(list(fields))


def gram(name):
    f = check('core', f'grams/protein/{name}.npy')
    a = np.load(f, mmap_mode='r', allow_pickle=False).astype('f4', copy=True)
    w = 4510 if name.startswith('c') else 2181
    assert a.shape == (w, w) and np.isfinite(a).all()
    if name == 'sw':
        s = np.sqrt(a.diagonal().clip(1))
        a /= s[:, None]
        a /= s[None, :]
    if name == 'lang':
        a += 1.0
        a *= 0.5
    if name == 'bert':
        a -= 0.55
        a /= 0.45
    np.clip(a, 0, 1, out=a)
    return a


def mats():
    c = gram('c0') * 0.54
    for j in range(1, 5):
        c += gram('c' + str(j)) * 0.115
    p = {k: gram(k) for k in ('sw', 'domain', 'lang', 'bert', 'seq', 'local', 'tetra')}
    p['blend'] = 0.44 * p['sw'] + 0.23 * p['domain'] + 0.145 * p['lang'] + 0.085 * p['bert'] + 0.10 * p['seq']
    p['residue'] = 0.40 * p['sw'] + 0.25 * p['domain'] + 0.16 * p['seq'] + 0.10 * p['local'] + 0.09 * p['tetra']
    p['context'] = 0.6 * p['lang'] + 0.4 * p['bert']
    return c, p
