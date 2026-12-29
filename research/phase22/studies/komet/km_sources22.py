"""Verify the archived implementation, eligible labels and each receiving bank."""

import ast
import hashlib
import json
import time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SIGNATURE = 'c7b94d33283f7982c26dd1ee9796d9df6bd13a853ff81568e059698a9884a5b7'
METHOD = '72b7a4846934ca32a179ece5675c4f12ca3c9fa2e41cbd03aac1a09af9fc16af'
MATERIAL = 'd4db2c968396c1708e92e81bbcf64ddfd3321d5a7b3ab20bb0faba518bb71e9f'
LAYERS = 'inputs/komet_match/r' + SIGNATURE[:8]
PRIOR = 'inputs/fam_profiles/phase13a_' + MATERIAL[:8]
OUTPUT = 'results/fam_support/kometA'
TRAIN = 19375
VALID = 2768
ASSESS = 5340
SIZE = TRAIN + VALID + ASSESS
STARTS = (7931, 9141, 9151)
EXPONENT = -5
ROUNDS = 50
NUCLEUS = ('F', 'B0', 'A0B0')
BANKS = (
    ('F',)
    + tuple(f'{arm}{i}' for arm in ('A', 'B') for i in range(5))
    + tuple(f'A{i}B{j}' for i in range(5) for j in range(5))
)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def vector(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, values):
    path.parent.mkdir(exist_ok=True, parents=True)
    work = path.with_name(path.name + '.part')
    if path.suffix == '.npz':
        with work.open('wb') as handle:
            np.savez(handle, **values)
    elif path.suffix == '.json':
        work.write_text(
            json.dumps(values, sort_keys=True, indent=1, allow_nan=False) + '\n', encoding='utf8', newline='\n'
        )
    else:
        raise ValueError('unrecognised suffix')
    work.replace(path)


def authors(folder, torch, device):
    path = folder / 'author.py'
    assert digest(path) == METHOD
    tree = ast.parse(path.read_text(encoding='utf8'))
    targets = {'Nystrom_X_cn', 'SVM_bfgs'}
    definitions = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name in targets]
    assert len(definitions) == 2 and set(t.name for t in definitions) == targets
    scope = dict(np=np, torch=torch, optim=torch.optim, time=time, device=device, mytype=torch.float32)
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), 'exec'), scope, scope)
    return {k: scope[k] for k in targets}


def verify(folder, prior):
    assert digest(folder / 'plan.json') == SIGNATURE
    plan = read(folder / 'plan.json')
    assert plan['inputs'] == digest(prior / 'inputs.json') == MATERIAL
    original = read(prior / 'inputs.json')
    assert plan['training_file'] == original['files']['train.npz']['sha256'] == digest(prior / 'train.npz')
    assert (
        plan['training'] == original['training_labels'] == TRAIN
        and not plan['ancillary_labels']
        and not original['extra_outcomes']
    )
    assert plan['exponent'] == EXPONENT and tuple(plan['seeds']) == STARTS and plan['steps'] == ROUNDS
    assert set(plan['files']) == {'author.py', 'assignment.npz'} and plan['files']['author.py']['sha256'] == METHOD
    for name, record in plan['files'].items():
        path = folder / name
        assert path.stat().st_size == record['bytes'] and digest(path) == record['sha256']
    with np.load(folder / 'assignment.npz', allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    assert {k: vector(v) for k, v in arrays.items()} == plan['layers']
    assert set(arrays) == {'x', 'proteins', 'A', 'B'}
    assert arrays['x'].shape == (4510, 128) and arrays['x'].dtype == np.uint8 and arrays['x'].any(1).all()
    assert arrays['proteins'].shape == (2181, 2181) and arrays['proteins'].dtype == np.float32
    assert np.isfinite(arrays['proteins']).all()
    with np.load(prior / 'train.npz', allow_pickle=False) as z:
        assert set(z.files) == {'training_label', 'connectivity', 'drug', 'protein', 'priorities'}
        for k in ('training_label', 'drug', 'protein'):
            arrays[k] = z[k]
            assert vector(arrays[k]) == original['example_arrays'][k]['sha256']
    d, t, y = arrays['drug'], arrays['protein'], arrays['training_label']
    assert len(d) == len(t) == SIZE and len(y) == TRAIN and set(np.unique(y)) == {0, 1}
    assert (
        not np.intersect1d(t[:TRAIN], t[-ASSESS:]).size and np.isin(t[TRAIN : TRAIN + VALID], t[:TRAIN]).sum() == 2767
    )
    assert len(np.unique(t[:TRAIN])) == 1744 and len(np.unique(t[-ASSESS:])) == 436
    for key in ('A', 'B'):
        assert arrays[key].shape == (2181,) and set(np.unique(arrays[key])) == set(range(5))
    return arrays


def role(arrays, name):
    t = arrays['protein']
    assert name in BANKS
    if name == 'F':
        fit = np.arange(TRAIN, dtype='i4')
        received = np.arange(TRAIN, SIZE, dtype='i4')
    else:
        hidden = np.zeros(len(t), bool)
        for arm, i in zip(name[::2], name[1::2], strict=True):
            hidden |= arrays[arm][t] == int(i)
        fit = np.flatnonzero(~hidden[:TRAIN]).astype('i4')
        received = np.flatnonzero(hidden).astype('i4')
        assert not np.intersect1d(t[fit], t[received]).size
    assert len(fit) > 11000 and len(np.unique(arrays['drug'][fit])) > 3000
    record = dict(
        bank=name,
        training=len(fit),
        proteins=len(np.unique(t[fit])),
        ligands=len(np.unique(arrays['drug'][fit])),
        positives=int(arrays['training_label'][fit].sum()),
        predictions=len(received),
        validation=int(np.sum((received >= TRAIN) & (received < TRAIN + VALID))),
        assessment=int(np.sum(received >= TRAIN + VALID)),
        training_sha256=vector(fit),
        predicted_sha256=vector(received),
    )
    return fit, received, record


def issuance(arrays):
    assert len(BANKS) == 36
    counts = np.zeros((2, SIZE), dtype='i4')
    roles = {}
    for name in BANKS:
        fit, q, info = role(arrays, name)
        roles[name] = info
        for k, arm in enumerate(('A', 'B')):
            if arm not in name:
                continue
            index = int(name[name.index(arm) + 1])
            chosen = q[arrays[arm][arrays['protein'][q]] == index]
            counts[k, chosen] += 1
    assert (counts == 6).all()
    return roles
