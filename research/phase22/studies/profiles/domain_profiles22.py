"""Read the exact historical D development materials and verify fresh profile scores."""

import hashlib
import json
import sys
import os
import profile_bindings as lib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import logit

HERE = Path(__file__).resolve().parent
CLEAN = HERE.parent / 'clean100'
sys.path.insert(0, str(CLEAN))

import core22 as old

N = old.N.parent / 'profiles'
VERSION = 'profileA'
ROOT = N / VERSION
OUTPUT=lib.output(N)
ACTIVE=OUTPUT if lib.FRESH else ROOT
REPORT=ACTIVE/'report'
FIT = old.FIT
APPLY = old.APPLY
KINDS = ('population', 'ordinary', 'conditioned', 'shuffled', 'masked')
STARTS = (960113, 866269, 792773)
HISTORICAL = 'breadth_mild_order'
PRIMARY = 'masked_blend'
LOCK = '9e6a7e164ef93fa6deb9031eb263de06a1bc2e604e7c301cd2ab281f35e15147'
PACK = '37d934aaa3bc3c325990863a34fd4dd53f67d982362ee67ca6b5b76cad7b64a6'
ELIGIBLE = 'bb84b72c0260bb7d8960d19073603c35f9865f27d15e0c94c46865d1ecdc8909'
PROGRAM = '31ddcc0dc3298e9780518b79555af3934b527c70f9391ed51947f6aa3e857046'
INDEX = '16336f79d0d7b2c164b3d62f06b371d4cb2a8ed0d410788476508fa6bf821d36'
LOCAL = {
    FIT: 'af159156153d421b4cd6a4af52598a1a372f91a5934704cf618df0ff9c651dfe',
    APPLY: 'dd490bebc24c8796ef0f739fb7fa1043c7ecd1a4cd51958a6b87a55877323a75',
}


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def sig(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def get(path):
    return json.loads(path.read_bytes())


def guard(path, signature):
    if sha(path) != signature:
        raise ValueError(f'Unexpected digest in {path.name}')
    return path


def sources(*extra):
    return {
        name: sha(HERE / name)
        for name in ('domain_profiles22.py', 'DESIGN.md', 'INTEGRATION.md', 'profiles22.py') + extra
    }


def inputs():
    guard(CLEAN / 'core22.py', 'dd5c41a96d9b54951d36d846c729d369b8cbac097983377f598cdc0ee399c0c5')
    guard(CLEAN / 'issue22.py', 'e8dde40052b290f6c954237be3f2f259b8584a27427027f066492d405efd6ce7')
    guard(CLEAN / 'review22.py', '2c1bbabc0bdd515883f024439bf83332386445972a7417a9670270a87aa47562')
    guard(HERE / 'profiles22.py', PROGRAM)
    folder = Path(os.environ['C2_INPUT'])/'inputs/brd_profiles/eligibleA_37d934aa' if lib.FRESH else N/'eligibleA'
    card = get(guard(folder / 'eligibility.json', ELIGIBLE))
    assert card['sha256'] == PACK and card['trained_rows'] == 77808
    assert card['protocol'] == sha(HERE/'DESIGN.md') and card['reader'] == lib.source('pack_profiles22.py')
    assert not any(
        card[k]
        for k in ('reads_probe_truth', 'ships_development_outcomes', 'ships_probe_outcomes', 'alternate_reference')
    )
    values = old.read(guard(folder / 'data.npz', PACK), 'targets', 'nominees')
    for k, v in values.items():
        assert card['data'][k]['sha256'] == sig(v)
    support = np.bincount(values['targets'], minlength=8336) > 0
    assert support.sum() == 6673
    return values['nominees'].astype('i4'), support


def check_remote():
    ids, support = inputs()
    if not lib.FRESH:
        guard(REPORT/'audit.json',lib.PINS['private_inputs']['profileA/report']['audit.json'])
    receipt = get(REPORT / 'audit.json')
    assert receipt['complete'] == 15 and len(receipt['fit_receipts']) == 15
    assert receipt['packet'] == PACK and receipt['eligibility'] == ELIGIBLE
    assert receipt['program'] == PROGRAM and receipt['nominees'] == sig(ids)
    pins = receipt['issued_files']
    assert len(pins) == 10
    for kind in KINDS:
        file = REPORT / (kind + '.json')
        checked = get(guard(file, pins[file.name]))
        assert checked['model'] == kind and not checked['reads_query_outcomes']
        assert checked['members_count'] == 9 and checked['batch_check'] < 1.0e-5
        assert checked['cohort'] == 13924 and checked['nominees'] == sig(ids)
        for seed in STARTS:
            ref = receipt['fit_receipts'][f'{kind}_{seed}']
            info = get(guard(ACTIVE / 'fits' / f'{kind}_{seed}.json', ref['receipt']))
            fit = info['fit']
            assert checked['members'][str(seed)] == ref['receipt']
            assert info['weights'] == ref['model'] and info['last'] == ref['checkpoint']
            assert fit['package'] == PACK and fit['program'] == PROGRAM and fit['eligibility'] == ELIGIBLE
            assert fit['threads'] == 4 and fit['snapshots'] == [11, 16, 21] and fit['rounds'] == 21
            assert fit['model'] == kind and fit['seed'] == seed and fit['train'] == 77808 and fit['queries'] == 13924
            assert not fit['development_outcomes'] and not fit['application_outcomes']
            assert fit['output_width'] == 6673 and fit['training_labels'] == 452769
            assert len(info['history']) == 21
        result = file.with_suffix('.npz')
        assert pins[result.name] == checked['output']
        data = old.read(guard(result, checked['output']))
        assert checked['raw_columns'] == {k: sig(v) for k, v in data.items()}
        for k in ('score', 'probability', 'extra_mass'):
            assert np.isfinite(data[k]).all() and 0.0 <= data[k].min() and data[k].max() <= 1.00001
        assert data['score'].shape == data['supported'].shape == (13924, 64)
        assert data['extra'].shape == data['extra_mass'].shape == (13924, 32)
        assert data['probability'].shape == (13924, 3)
        np.testing.assert_allclose(data['probability'].sum(1), 1.0, atol=2.0e-6, rtol=0.0)
        np.testing.assert_array_equal(data['supported'], support[ids])
        assert not data['score'][~support[ids]].any()
        assert data['extra'].min() >= 0 and data['extra'].max() < 8336 and support[data['extra']].all()
        assert (np.diff(np.sort(data['extra'], axis=1), axis=1) > 0).all()
        assert not (np.diff(data['extra_mass'], axis=1) > 0).any()
        # Check score identity for proposals appearing in both output streams.
        for i in range(0, len(ids), 256):
            sl = slice(i, i + 256)
            row, left, right = np.where(ids[sl, :, None] == data['extra'][sl, None, :])
            np.testing.assert_array_equal(data['score'][sl][row, left], data['extra_mass'][sl][row, right])
    return sha(REPORT / 'audit.json')


def prior_order(a):
    root = old.N / 'decisions/reporting'
    meta = get(guard(root / 'lock.json', LOCK))
    assert meta['primary']['primary'] == HISTORICAL and not meta['uses_application_labels']
    path = root / ('oof.npz' if a.stage == FIT else 'forecast.npz')
    entries = old.read(guard(path, meta['files'][path.name]), 'phase17', 'phase20', HISTORICAL)
    if a.stage == FIT:
        np.testing.assert_array_equal(a.order, entries['phase17'])
        np.testing.assert_array_equal(a.diag, entries['phase20'])
        return np.take_along_axis(a.ids, entries[HISTORICAL], axis=1)
    labels = a.axis[a.ids]
    np.testing.assert_array_equal(np.take_along_axis(labels, a.order, axis=1), entries['phase17'])
    np.testing.assert_array_equal(np.take_along_axis(labels, a.diag, axis=1), entries['phase20'])
    equal = labels[:, None, :] == entries[HISTORICAL][:, :, None]
    assert (equal.sum(2) == 1).all()
    return np.take_along_axis(a.ids, np.argmax(equal, axis=2), axis=1)


def historical(a):
    ids = lambda order: np.take_along_axis(a.ids, order, axis=1)
    return dict(phase17=ids(a.order), phase20=ids(a.diag), breadth_mild_order=prior_order(a))


def panel(stage):
    panel = old.source(stage)
    axis, _ = inputs()
    sl = slice(0, 13824) if stage == FIT else slice(13824, None)
    np.testing.assert_array_equal(panel.ids, axis[sl])
    return panel


def forecast(stage, kind):
    assert kind in KINDS
    sl = slice(0, 13824) if stage == FIT else slice(13824, None)
    values = old.read(REPORT / (kind + '.npz'))
    return SimpleNamespace(**{name: data[sl].copy() for name, data in values.items()})


def reference_truth(a):
    assert a.stage == FIT
    with np.load(guard(old.C / 'D/index.npz', INDEX), allow_pickle=False) as f:
        dev = f['dev']
        lookup = np.full(int(f['n']), -1, 'i4')
        lookup[dev] = np.arange(len(dev))
        q = lookup[f['q']]
        eligible = q >= 0
        y = csr_matrix((np.ones(int(eligible.sum()), 'i1'), (q[eligible], f['t'][eligible])), shape=(len(dev), 8336))
    np.testing.assert_array_equal(y.indptr[1:] - y.indptr[:-1], a.total)
    np.testing.assert_array_equal(targets(y, a.ids), a.y)
    return y


def targets(labels, ids):
    assert len(ids) == labels.shape[0] and ids.max() < labels.shape[1] and ids.min() >= 0
    values = np.asarray(labels[np.arange(len(ids)).repeat(ids.shape[1]), ids.ravel()]).reshape(ids.shape)
    assert np.isin(values, [0, 1]).all()
    return values.astype('i1')


def reorder(order, aligned, valid):
    assert valid.shape == aligned.shape == order.shape
    scores = np.where(valid, aligned, -np.inf)
    ranks = np.argsort(-scores, axis=1, kind='stable')
    ordinal = np.cumsum(valid, axis=1) - 1
    z = order.copy()
    i, j = np.nonzero(valid)
    z[i, j] = order[i, ranks[i, ordinal[i, j]]]
    np.testing.assert_array_equal(np.sort(z, axis=1), np.sort(order, axis=1))
    assert not np.any(z[~valid] != order[~valid])
    return z


def direct_policies(a, net):
    numeric = net.score.astype(float)
    available = net.supported
    assert numeric.shape == available.shape == a.ids.shape and available.sum(1).min() >= 14
    raw = np.where(available, logit(numeric.clip(1.0e-9, 1.0 - 1.0e-9)), -1.0e3)
    z = old.prior.pp.centre(raw)
    original = old.prior.pp.centre(a.display)
    gate = old.prior.pp.centre(a.gate)
    mix = original + np.where(available, 0.25 * (z - original), 0.0)
    permit = gate + np.where(available, 0.25 * (z - gate), 0.0)
    base = np.take_along_axis(a.ids, a.order, axis=1)
    eligible = np.take_along_axis(available, a.order, axis=1)
    fixed = lambda value: reorder(base, np.take_along_axis(value, a.order, axis=1), eligible)
    take = lambda order: np.take_along_axis(a.ids, order, axis=1)
    return dict(
        blend=fixed(mix),
        only=fixed(z),
        best64=take(np.argsort(-z, axis=1, kind='stable')[:, :10]),
        admit=take(old.prior.pp.ranked(permit, mix, a.rare)),
        unrestricted=net.extra[:, :10],
    )


def check_order(a, order):
    assert order.dtype.kind in 'iu' and order.shape == (a.n, 10)
    assert order.min() >= 0 and order.max() < len(a.axis)
    assert (np.diff(np.sort(order, axis=1), axis=1) > 0).all()
