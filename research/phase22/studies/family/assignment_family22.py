"""Matched biological-block omissions for the held-protein development study."""

import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
from family_bindings import BASE_CODE, canonical_input
sys.path.insert(0, str(BASE_CODE))
from f5_data import ALL, TE, TR, VA, array_digest, check, digest, gram, require

FORMAT = 'd4db2c968396c1708e92e81bbcf64ddfd3321d5a7b3ab20bb0faba518bb71e9f'
PREFIX = 'inputs/fam_profiles/phase13a_' + FORMAT[:8]
KINDS = ('random', 'together', 'apart')
REPEATS = (450613, 560219, 789113)
STEPS = 4
BLOCKS = 5
K = 8


def metadata(folder):
    file = folder / 'inputs.json'
    canonical_input(file, FORMAT)
    card = json.loads(file.read_bytes())
    require(card['training_labels'] == TR and not card['extra_outcomes'], 'label scope')
    require(card['basis'] == digest(BASE_CODE / 'materials.json'), 'matrix manifest drift')
    require(tuple(card['seeds']) == REPEATS and len(card['files']) == 13, 'definition changed')
    return card


def unpack(folder, temporary):
    from inputs_family22 import restored

    card = metadata(folder)
    dest = temporary / 'grams/protein'
    dest.mkdir(parents=True, exist_ok=True)
    os.environ['F5_CORE'] = str(temporary)
    for key in card['kernels']:
        package = folder / (key + '.npz')
        info = card['files'][package.name]
        require(info['sha256'] == digest(package), 'transfer error in ' + package.name)
        final = dest / (key + '.npy')
        if not final.exists():
            part = dest / (key + '.pending')
            with np.load(package, allow_pickle=False) as packed:
                header, matrix = restored(packed, info)
                with part.open('wb') as stream:
                    stream.write(header)
                    stream.write(matrix)
                del header, matrix
            require(digest(part) == info['original'], 'reconstruction drift ' + key)
            part.replace(final)
        check('core', 'grams/protein/' + key + '.npy')


def read_rows(folder):
    card = metadata(folder)
    packet = folder / 'train.npz'
    require(digest(packet) == card['files']['train.npz']['sha256'], 'training packet changed')
    with np.load(packet, allow_pickle=False) as z:
        assert set(z.files) == {'training_label', 'connectivity', 'drug', 'protein', 'priorities'}
        for key in z.files:
            assert array_digest(z[key]) == card['example_arrays'][key]['sha256']
        d, t, g, y, priority = [z[k] for k in ('drug', 'protein', 'connectivity', 'training_label', 'priorities')]
    assert len(d) == len(t) == len(g) == ALL and len(y) == TR and set(np.unique(y)) == {0.0, 1.0}
    assert priority.shape == (len(REPEATS), 2181) and not np.intersect1d(t[:TR], t[-TE:]).size
    assert len(np.unique(t[:TR])) == 1744 and len(np.unique(t[-TE:])) == 436
    return d, t, g, y, priority


def kernel():
    raw = 0.55 * gram('sw') + 0.30 * gram('domain') + 0.15 * gram('seq')
    combined = (raw + raw.T) * 0.5
    np.fill_diagonal(combined, 0.0)
    assert np.array_equal(combined, combined.T) and np.isfinite(combined).all()
    return combined


def weights(similarity, present):
    # Keep the eight closest training neighbours for each receiver.
    distances = similarity[:, present]
    donors = np.argsort(-distances, axis=1, kind='stable')[:, :K]
    neighbours = present[donors]
    raw = np.take_along_axis(distances, donors, axis=1).astype('d')
    assert not (neighbours == np.arange(len(similarity))[:, None]).any()
    assert raw.min() > 0
    links = raw**2
    links /= links.sum(axis=1, keepdims=True)
    w = np.zeros((len(similarity), len(present)), dtype='d')
    np.put_along_axis(w, donors, links, axis=1)
    np.testing.assert_allclose(w.sum(1), 1.0)
    return w, neighbours, raw


def shuffled(degrees, priority):
    # Equalise row mass in the original random assignment first.
    order = np.lexsort((priority, -degrees))
    out = np.full(len(degrees), -1, 'i4')
    mass = np.zeros(BLOCKS, 'i4')
    for i in order:
        smallest = np.flatnonzero(mass == mass.min())
        fold = smallest[int(priority[i]) % len(smallest)]
        mass[fold] += degrees[i]
        out[i] = fold
    assert np.all((out >= 0) & (out < BLOCKS)) and np.ptp(mass) <= degrees.min()
    return out


def adjust(affinity, initial, degrees, priority, sign):
    """Change the local graph cut only by swaps within exact degree strata."""
    assert sign in (-1, 1)
    m = len(initial)
    labels = initial.copy()
    matrix = np.ascontiguousarray(affinity + affinity.T, dtype='d')

    def exact():
        return np.column_stack([matrix[:, labels == fold].sum(1) for fold in range(BLOCKS)])

    mass = exact()

    def score():
        return float(0.5 * mass[np.arange(m), labels].mean())

    records = [score()]
    tally = []
    groups = {k: np.flatnonzero(degrees == k) for k in np.unique(degrees)}
    order = np.argsort(priority, kind='stable')
    for iteration in range(STEPS):
        exchanges = 0
        for i in order if iteration % 2 == 0 else order[::-1]:
            opts = groups[degrees[i]]
            left = labels[i]
            opts = opts[labels[opts] != left]
            if not len(opts):
                continue
            right = labels[opts]
            difference = mass[i, right] - mass[i, left] + mass[opts, left] - mass[opts, right] - 2.0 * matrix[i, opts]
            chosen = int(np.argmax(sign * difference))
            if sign * difference[chosen] <= 1.0e-10:
                continue
            j = opts[chosen]
            fold = labels[j]
            move = matrix[j] - matrix[i]
            mass[:, left] += move
            mass[:, fold] -= move
            labels[i], labels[j] = fold, left
            exchanges += 1
        direct = exact()
        np.testing.assert_allclose(mass, direct, atol=1.0e-10, rtol=0.0)
        records.append(score())
        tally.append(exchanges)
    assert np.min(sign * np.diff(records)) >= -1.0e-10
    for k, ids in groups.items():
        np.testing.assert_array_equal(
            np.bincount(initial[ids], minlength=BLOCKS), np.bincount(labels[ids], minlength=BLOCKS)
        )
    return labels, dict(graph_mass=records, exchanges=tally)


def designs(t, priority, similarity):
    degree = np.bincount(t[:TR], minlength=len(similarity))
    present = np.flatnonzero(degree)
    missing = np.flatnonzero(degree == 0)
    rows = degree[present]
    w, neighbours, scores = weights(similarity, present)
    mapping = {}
    reports = {}
    for repetition, seed in enumerate(REPEATS):
        tie = priority[repetition]
        initial = shuffled(rows, tie[present])
        for kind in KINDS:
            extra = {}
            if kind == 'random':
                groups = initial
            else:
                groups, extra = adjust(w[present], initial, rows, tie[present], 1 if kind == 'together' else -1)
            assignment = np.full(len(similarity), -1, 'i4')
            assignment[present] = groups
            if kind == 'random':
                assignment[missing] = (tie[missing] % BLOCKS).astype('i4')
            else:
                # No other unknown receptor or submitted row can affect this choice.
                mass = np.column_stack([w[missing][:, groups == f].sum(1) for f in range(BLOCKS)])
                shift = (tie[missing] % BLOCKS).astype('i4')
                cycle = (shift[:, None] + np.arange(BLOCKS)) % BLOCKS
                preference = mass if kind == 'together' else -mass
                winner = np.argmax(np.take_along_axis(preference, cycle, axis=1), axis=1)
                assignment[missing] = cycle[np.arange(len(missing)), winner]
            assert assignment.min() == 0 and assignment.max() == BLOCKS - 1
            for fold in range(BLOCKS):
                assert (initial == fold).sum() == (groups == fold).sum()
                assert rows[initial == fold].sum() == rows[groups == fold].sum()
            ident = f'{kind}_{repetition}'
            removed = assignment[neighbours] == assignment[:, None]
            close = scores[:, 0]
            mass = np.sum(scores**2 * removed, axis=1) / np.sum(scores**2, axis=1)
            omission = {}
            for role, index in (('eligible', present), ('validation', t[TR : TR + VA]), ('scored', t[-TE:])):
                omission[role] = dict(
                    nearest=float(removed[index, 0].mean()),
                    weighted=float(mass[index].mean()),
                    close=float(close[index].mean()),
                )
            mapping[ident] = assignment
            reports[ident] = dict(
                kind=kind,
                repetition=repetition,
                seed=seed,
                assignment=array_digest(assignment),
                omitted_pairs=np.bincount(assignment[t[:TR]], minlength=5).tolist(),
                receptors=np.bincount(groups, minlength=5).tolist(),
                removed=omission,
                **extra,
            )
    return mapping, reports


def state(directory):
    d, t, g, y, p = read_rows(directory)
    affinity = kernel()
    mapping, report = designs(t, p, affinity)
    return (d, t, g, y), mapping, report


if __name__ == '__main__':
    import argparse

    cli = argparse.ArgumentParser()
    cli.add_argument('folder', type=Path)
    args = cli.parse_args()
    _, mapping, report = state(args.folder)
    for key, record in report.items():
        print(
            key,
            record['omitted_pairs'],
            *[round(record['removed'][g]['nearest'], 3) for g in ('eligible', 'validation', 'scored')],
            record['assignment'][:12],
            flush=True,
        )
