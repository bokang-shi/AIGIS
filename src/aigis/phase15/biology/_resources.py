"""Read only the target index, reference records and fitted statistics used in Phase XV."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix


N = 2637
T = 2117
SOURCES = ("W", "B", "C", "P23")
TAGS = {"all": "23", "early": "dev"}


def competition(root):
    return Path(root) / "phase13_2026-12-18" / "competition" / "outputs"


def index(root, source):
    if source not in {"B", "C", "P23"}:
        raise ValueError(f"Invalid local bank {source!r}")
    return Path(root) / "phase13_2026-12-18" / "analogues" / "indices" / f"{source}.npz"


def tissue(root):
    return Path(root) / "phase12_expansion_2026-12-16" / "wide_views" / "biological.npz"


def fitted(root):
    return Path(root) / "phase15_2026-12-19" / "biological"


def directory(root, source, era):
    if era not in TAGS:
        raise ValueError(
            "Use era='all' for prediction or 'early' for the earlier reference."
        )
    if source in ("W", "M"):
        return competition(root) / "breadth" / era
    if source in ("B", "C", "P23"):
        return competition(root) / "local" / source
    raise ValueError(f"Invalid source {source!r}")


def inventory(root, era="all"):
    """Yield inference resources. Development replay arrays are intentionally separate."""
    archive = competition(root)
    yield archive / "ppb36" / "axes.tsv"
    yield tissue(root)
    for name in ("table", "weak", "parts"):
        yield archive / "breadth" / f"{name}.npz"
    for source in SOURCES:
        folder = directory(root, source, era)
        if source != "W":
            yield index(root, source)
        yield folder / "matrix.npy"
        yield folder / "shape.npz"
    yield directory(root, "W", "all") / "links.npz"
    if era != "all":
        yield directory(root, "W", era) / "links.npz"
    yield fitted(root) / f"anchor_{TAGS[era]}.npz"
    yield fitted(root) / "frozen_offsets.json"


def read(path, *keys):
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in keys or data.files}


def axis(root):
    """Only metadata fields are used. The file has no query outcomes."""
    with (competition(root) / "ppb36" / "axes.tsv").open(
        encoding="utf-8-sig", newline=""
    ) as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    if [int(row["t"]) for row in rows] != list(range(N)):
        raise ValueError("Unrecognised Phase XV target order.")
    targets = [row["target"] for row in rows]
    global_ids = np.array([int(row["global_id"]) for row in rows], dtype=np.int64)
    shared = np.flatnonzero([row["both"].lower() == "true" for row in rows]).astype(
        np.int64
    )
    if len(set(targets)) != N or len(shared) != T or len(np.unique(global_ids)) != N:
        raise ValueError("Incorrect target catalogue or shared subset.")
    return targets, global_ids, shared


def shared_axis(root):
    """Sorted 2,117 global target positions within the 2,637-protein catalogue."""
    return axis(root)[2]


def global_to_shared(root):
    """Map a global target position to a shared column, or -1 outside that universe."""
    rev = np.full(N, -1, np.int32)
    rev[shared_axis(root)] = np.arange(T)
    return rev


def shared_to_wide(root):
    targets, _, shared = axis(root)
    identifiers = read(competition(root) / "breadth" / "table.npz", "ids")["ids"]
    lookup = {value: i for i, value in enumerate(identifiers)}
    result = np.array([lookup[targets[j]] for j in shared])
    if len(lookup) != len(identifiers) or len(np.unique(result)) != T:
        raise ValueError("Duplicate Broad target mapping.")
    return result


def sparse_axis(root):
    """The same sparse subset is used for both reference horizons."""
    counts = read(directory(root, "W", "all") / "links.npz", "active")["active"]
    return shared_axis(root)[counts[shared_to_wide(root)] <= 128].astype(np.int16)


def observations(root, source):
    data = read(index(root, source), "parents", "observations")
    i, e, t, y = data["observations"].T
    n = len(data["parents"])
    if (
        i.min() < 0
        or i.max() >= n
        or t.min() < 0
        or t.max() >= N
        or e.min() < 0
        or e.max() > (2 if source == "B" else 1)
        or y.min() < 0
        or y.max() > 1
    ):
        raise ValueError(f"Invalid reference records for {source}.")
    return n, i, e, t, y


def _matrix(i, t, n, width=N):
    a = csr_matrix((np.ones(len(i), np.int8), (i, t)), shape=(n, width))
    a.data[:] = 1
    return a


def wide_associations(root, era, *, full=False):
    """Return active and measured weak CSR matrices in the exact W matrix row order."""
    folder = directory(root, "W", era).parent
    table = read(folder / "table.npz", "m", "ids", "q", "t")
    weak = read(folder / "weak.npz", "q", "t")
    rows = read(folder / "parts.npz", era)[era]
    if full:
        target = np.arange(len(table["ids"]))
        width = len(target)
    else:
        lookup = {key: j for j, key in enumerate(axis(root)[0])}
        target = np.array([lookup.get(k, -1) for k in table["ids"]], dtype=np.int32)
        width = N

    def build(records):
        col = target[records["t"]]
        ok = col >= 0
        return _matrix(records["q"][ok], col[ok], len(table["m"]), width)[rows]

    return build(table), build(weak)


def pack(active, weak):
    if active.shape != weak.shape or active.multiply(weak).nnz:
        raise ValueError("Conflicting active and weak records in packed bank.")
    pos, neg = active.tocoo(), weak.tocoo()
    ptr = np.ascontiguousarray(active.indptr + weak.indptr, dtype=np.int32)
    rows = np.concatenate((pos.row, neg.row))
    targets = np.concatenate((pos.col, -neg.col - 1))
    keys = np.ascontiguousarray(
        targets[np.argsort(rows, kind="stable")], dtype=np.int16
    )
    return ptr, keys


def packed_bank(root, k, era="all"):
    """Return row pointer int32[n_ligands+1] and signed target keys int16[n_records].

    Nonnegative keys are active. A weak record for target t is encoded as -t-1.
    W and M use identical records. M differs only in the ligand retrieval metric.
    """
    if era not in TAGS:
        raise ValueError(f"Unknown reference horizon {era!r}.")
    if k in ("W", "M"):
        return pack(*wide_associations(root, era))
    n, i, _, t, y = observations(root, k)
    active = _matrix(i[y > 0], t[y > 0], n)
    weak = _matrix(i[y == 0], t[y == 0], n)
    # Collapse across endpoints only for ligand retrieval. Positive evidence prevails.
    return pack(active, weak - weak.multiply(active))
