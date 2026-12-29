"""Build the isolated D learning packet. No truth outside the training bank is exported."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ['AIGIS_ROOT'])
DEST = ROOT / HERE.parent.name / 'results/profiles'
PIN = DEST.parent / 'clean100/breadth/packet.json'
REGISTRY = ROOT / 'phase13_2026-12-18/competition/outputs/hcb'
FP = ROOT / 'phase16_2026-12-20/fda/cache/D_fp.npy'
KEY = '16336f79d0d7b2c164b3d62f06b371d4cb2a8ed0d410788476508fa6bf821d36'
FP_KEY = '21c724af5cee8af03425f1c9f9ede6b828710fc502595c9d52eaf56acdedd632'
PROBE_KEY = 'a8ca68ad27e2de0a8d6084d189327880689c392fc0971edc409e83e45b8dbe88'
AXIS = 'fd4126b71823ee022a86e46b2f13ce3f10f4842859b862b482a2316a2fd1e7a2'
SALT = 941703


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def sig(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def commit(path, record):
    f = path.with_suffix('.draft')
    f.write_text(json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + '\n', encoding='utf8', newline='\n')
    assert not path.exists()
    f.replace(path)


def subset(rows):
    # Read dense fingerprints in small sequential strips, even on memory-limited hosts.
    blob = np.load(FP, mmap_mode='r', allow_pickle=False)
    assert blob.shape == (862077, 5, 256) and blob.dtype == np.uint8 and blob.flags.c_contiguous
    assert len(np.unique(rows)) == len(rows) and rows.min() >= 0 and rows.max() < len(blob)
    order = np.argsort(rows)
    sorted_rows = rows[order]
    result = np.empty((len(rows), 5, 256), 'u1')
    with FP.open('rb') as stream:
        stream.seek(blob.offset)
        for begin in range(0, len(blob), 4096):
            n = min(4096, len(blob) - begin)
            block = np.fromfile(stream, dtype='u1', count=n * 1280).reshape(n, 5, 256)
            left, right = np.searchsorted(sorted_rows, [begin, begin + n])
            result[order[left:right]] = block[sorted_rows[left:right] - begin]
        assert stream.read(1) == b''
    assert result[:, 0].any(1).all()
    return result


def run():
    inputs = {}

    def check(path, tag):
        assert sha(path) == tag
        inputs[path.relative_to(ROOT).as_posix()] = tag
        return path

    packet = json.loads(check(PIN, AXIS).read_bytes())
    assert not packet['reads_application_labels'] and not packet['uses_external_assays']
    assert not packet['selected_from_historical_scores']
    index = check(REGISTRY / 'D/index.npz', KEY)
    assert all(packet[group]['paths'][index.relative_to(ROOT).as_posix()] == KEY for group in ('fit', 'apply'))
    with np.load(index, allow_pickle=False) as f:
        assert int(f['n']) == 862077 and len(f['tids']) == 8336
        rows = f['q']
        cols = f['t']
        assert len(rows) == len(cols) == 1639867
        ref = f['ref']
        dev = f['dev']
        group = f['groups']
        assert (len(ref), len(dev)) == (848253, 13824)
        assert len(np.unique(np.r_[ref, dev])) == 862077
        assert not np.intersect1d(group[ref], group[dev]).size
        assert len(np.unique(group[dev])) == 5177
    eligible = np.zeros(862077, bool)
    eligible[ref] = True
    counts = np.bincount(rows, minlength=862077)[ref]
    assert counts.sum() == 1639867 - 26487 and counts.min() == 1
    strata = (counts >= 2).astype(int) + (counts >= 5).astype(int)
    totals = np.bincount(strata)
    np.testing.assert_array_equal(totals, [528744, 280605, 38904])
    assert counts[strata == 2].sum() == 384904
    rng = np.random.default_rng(SALT)
    train = np.sort(
        np.r_[
            rng.choice(ref[strata == 0], 19452, replace=False),
            rng.choice(ref[strata == 1], 19452, replace=False),
            ref[strata == 2],
        ]
    )
    assert len(train) == 77808 and eligible[train].all()
    assert not np.intersect1d(group[train], group[dev]).size
    # Restrict the labelled rows before building any training matrix.
    mapping = np.full(862077, -1, 'i4')
    mapping[train] = np.arange(len(train))
    selected = mapping[rows] >= 0
    assert eligible[rows[selected]].all()
    labels = csr_matrix(
        (np.ones(int(selected.sum()), 'i1'), (mapping[rows[selected]], cols[selected])), shape=(len(train), 8336)
    )
    assert labels.data.max() == 1 and labels.nnz == selected.sum()
    np.testing.assert_array_equal(np.bincount(rows, minlength=862077)[train], np.diff(labels.indptr))
    support = np.bincount(labels.indices, minlength=8336)
    print(
        'eligible',
        len(ref),
        'selected',
        len(train),
        'associations',
        labels.nnz,
        'targets',
        np.sum(support > 0),
        flush=True,
    )
    axes = []
    for partition, path in [
        ('fit', 'phase17_2026-12-20/fda/learned/D/ridge-historical-conditional/old_posterior.npz'),
        ('apply', 'phase17_2026-12-20/fda/locked/D/apply/old.npz'),
    ]:
        with np.load(check(ROOT / path, packet[partition]['paths'][path]), allow_pickle=False) as archive:
            ids = archive['ids'].astype('i4')
        assert sig(ids[:, :24]) == packet[partition]['axis']
        assert ids.shape == ((13824 if partition == 'fit' else 100), 64)
        assert ids.min() >= 0 and ids.max() < 8336 and (np.diff(np.sort(ids, axis=1), axis=1) > 0).all()
        axes.append(ids)
    offers = np.concatenate(axes).astype('i2')
    with np.load(check(REGISTRY / 'probes.npz', PROBE_KEY), allow_pickle=False) as probes:
        x = probes['x']
    assert x.shape == (100, 5, 256) and x.dtype == np.uint8
    check(FP, FP_KEY)
    features = np.concatenate([subset(np.r_[train, dev]), x])
    assert features.shape == (77808 + 13824 + 100, 5, 256)
    out = Path(os.environ['C2_INPUT'])/'inputs/brd_profiles/eligibleA_37d934aa'
    assert not out.resolve().is_relative_to(DEST.resolve())
    out.mkdir(parents=True, exist_ok=True)
    target = out / 'data.npz'
    note = out / 'eligibility.json'
    assert not target.exists() and not note.exists()
    data = dict(
        fingerprints=features,
        ptr=labels.indptr.astype('i4'),
        targets=labels.indices.astype('i2'),
        nominees=offers,
        population=totals.astype('i4'),
    )
    temp = target.with_suffix('.draft')
    with temp.open('wb') as stream:
        np.savez_compressed(stream, **data)
    temp.replace(target)
    with np.load(target, allow_pickle=False) as z:
        assert set(z.files) == set(data)
        for k, v in data.items():
            np.testing.assert_array_equal(z[k], v)
    card = dict(
        protocol=sha(HERE / 'DESIGN.md'),
        reader=sha(Path(__file__)),
        reference='D, historical mixed ChEMBL 34',
        reference_rows=len(ref),
        reference_groups=len(np.unique(group[ref])),
        development_rows=len(dev),
        development_groups=len(np.unique(group[dev])),
        application=100,
        trained_rows=len(train),
        training_groups=len(np.unique(group[train])),
        labels=int(labels.nnz),
        positive_targets=int(np.sum(support > 0)),
        classes=totals.tolist(),
        train_sha256=sig(train),
        group_sha256=sig(group[train]),
        development_sha256=sig(dev),
        salt=SALT,
        reads_probe_truth=False,
        ships_development_outcomes=False,
        ships_probe_outcomes=False,
        class_counts_only_from_eligible_rows=True,
        alternate_reference=False,
        inputs=inputs,
        data={k: dict(shape=list(v.shape), dtype=str(v.dtype), sha256=sig(v)) for k, v in data.items()},
        sha256=sha(target),
        bytes=target.stat().st_size,
    )
    # Save this packer's own receipt separately. The recovered historical card
    # must then match its archival digest exactly, including every material hash.
    import profile_bindings as lib
    commit(out/'packing.json',card)
    restored={**card,'reader':lib.source('pack_profiles22.py')}
    expected=lib.PINS['private_inputs']['eligibleA']['eligibility.json']
    body=(json.dumps(restored,indent=2,sort_keys=True,allow_nan=False)+'\n').encode('utf8')
    assert hashlib.sha256(body).hexdigest()==expected
    commit(note,restored)
    print('ready', card['bytes'], card['sha256'], sha(note), flush=True)


if __name__ == '__main__':
    run()
