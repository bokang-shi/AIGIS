"""Reconstruct development-only training inputs from private Phase XIII–XV resources.

This module is unnecessary at prediction time. No blind outcomes or temporal evaluation
partitions are used to train the witness correction.
"""

from pathlib import Path
import ctypes
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, vstack
from scipy.special import softmax

from aigis.phase15.biology import structural
from aigis.phase15.witness.history import Candidates, History, TARGETS, default_location
from aigis.phase15.witness.retrieval import profiles


def frozen(root):
    return Path(root) / "phase15_2026-12-19" / "fusion"


def read(path, name):
    with np.load(path, allow_pickle=False) as data:
        return data[name]


def rebuild_anchor(root):
    """Re-evaluate the frozen pre-pair development stack before training this stage."""
    import os

    os.environ["AIGIS_ROOT"] = str(Path(root).resolve())
    from aigis.phase15._stack.development import prepair

    packet, (prior, initial) = prepair()
    leader, front = packet[-1]["leader"]
    return save_anchor(
        root,
        dict(
            q=packet[0]["q"],
            t=packet[0]["t"],
            leader=leader,
            front=front,
            prior=prior,
            initial=initial,
        ),
    )


def save_anchor(root, features):
    """Save the four outputs of the fixed pre-pair stack. Require the original row order."""
    dest = default_location(root).parent / "development_anchor.npz"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with np.load(frozen(root) / "combined_anchor.npz") as rows:
        for name in ("q", "t"):
            np.testing.assert_array_equal(features[name], rows[name])
    payload = {
        k: np.asarray(features[k], np.float32)
        for k in ("leader", "front", "prior", "initial")
    }
    if any(
        x.shape != features["q"].shape or not np.all(np.isfinite(x))
        for x in payload.values()
    ):
        raise ValueError("Invalid pre-pair score array")
    with dest.open("xb") as file:
        np.savez_compressed(file, **payload)
    return dest


def make_graphs(root, eligible):
    nodes = np.flatnonzero(eligible)
    s = structural(root, nodes)
    # A sparse donor-to-recipient matrix with up to 16 neighbours per recipient.
    graphs = {}
    kernels = {
        "struct": 0.43 * s["homo"] + 0.57 * s["fold"],
        "function": 0.66 * s["function"] + 0.34 * s["pathway"],
    }
    for name, kernel in kernels.items():
        sim = np.zeros((TARGETS, TARGETS), np.float32)
        sim[np.ix_(nodes, nodes)] = kernel
        np.fill_diagonal(sim, 0)
        ix = np.argpartition(-sim, 16, axis=1)[:, :16]
        v = np.take_along_axis(sim, ix, axis=1)
        v *= v > 0.07
        v = v**2 / (0.04 + (v**2).sum(1)[:, None])
        a = csr_matrix(
            (v.ravel(), (ix.ravel(), np.repeat(np.arange(TARGETS), 16))),
            shape=sim.shape,
        )
        a.eliminate_zeros()
        graphs[name] = a
    return graphs


def _read_sparse(path, rows, targets, size):
    with np.load(path) as z:
        # Build only the requested development rows.
        q = z["q"]
        reverse = np.full(size, -1, np.int32)
        reverse[rows] = np.arange(len(rows))
        mapped = reverse[q]
        t = targets[z["t"]]
        ok = (mapped >= 0) & (t >= 0)
        return csr_matrix(
            (np.ones(ok.sum(), np.float32), (mapped[ok], t[ok])),
            shape=(len(rows), TARGETS),
        )


def _labels(root, axes, wide_rows):
    r = Path(root) / "phase13_2026-12-18"
    o = r / "competition/outputs"
    w = o / "breadth"
    records = pd.read_table(r / "banks/mask_23/records.tsv.gz", usecols=["q", "t", "y"])
    historical = (
        records.loc[records.t.isin(axes.t[axes.both])]
        .groupby(["q", "t"], as_index=False)
        .y.max()
    )
    source = pd.read_table(o / "sets/23.tsv", usecols=["source"]).source.map(
        {"late": 0, "article": 1}
    )
    if source.isna().any():
        raise ValueError("Unexpected historical source")

    def old(label):
        a = historical.loc[historical.y == label]
        return csr_matrix(
            (np.ones(len(a), np.float32), (a.q, a.t)), shape=(len(source), TARGETS)
        )

    with np.load(w / "table.npz") as data:
        mapping = pd.Index(axes.target).get_indexer(data["ids"])
        n = len(data["key"])
        reverse = pd.Index(data["ids"]).get_indexer(axes.target)
    active = read(w / "all/links.npz", "active")
    support = np.where(reverse >= 0, active[reverse], 0)
    pos = vstack(
        (old(1), _read_sparse(w / "table.npz", wide_rows, mapping, n)), format="csr"
    )
    neg = vstack(
        (old(0), _read_sparse(w / "weak.npz", wide_rows, mapping, n)), format="csr"
    )
    src = np.r_[source.to_numpy(dtype=np.int64), np.full(len(wide_rows), 2, np.int64)]
    return pos, neg, src, support


def _source_metadata(root, wide):
    r = Path(root) / "phase13_2026-12-18"
    o = r / "competition/outputs"
    w = o / "breadth"
    base = Path(root) / "phase14_2026-12-19" / "fusion"
    batch = {}
    for key, source, name in (
        ("broad", "broad23", "wide_rank"),
        ("general", "general23", "aigis_expand"),
    ):
        old = read(base / (source + ".npz"), name + "__both")[:, :10]
        batch[key] = np.concatenate((old, wide[name][:, :10]))
    for tag in ("B", "C", "P23", "W"):
        if tag == "W":
            hist = read(w / "hits/23/000000.npz", "nearest")
        else:
            with np.load(r / "analogues/hits" / tag / "23.npz") as f:
                if "tanimoto" in f:
                    hist = f["tanimoto"]
                else:
                    d = f["sim"][:, 0]
                    hist = d / (2.0 - d)
        batch["dist" + tag] = np.r_[hist, wide["dist" + tag]]
    newer = read(w / "parts.npz", "dev")[wide["ids"]]
    selected = read(o / "forward34/split.npz", "dev")[wide["ids"]]
    np.testing.assert_array_equal(selected, newer)
    packed = np.empty((len(newer), 5, 256), np.uint8)
    for block in np.unique(newer // 8192):
        mask = newer // 8192 == block
        bits = read(w / "blocks" / f"{block * 8192:07d}.npz", "x")
        packed[mask] = bits[newer[mask] % 8192]
    batch["fp"] = np.concatenate((read(o / "local/23.npz", "five"), packed))
    return batch, selected


def load(root, *, history=None, anchor=None):
    """Load the 18,324 historic and 3,532 newer queries for training or replay."""
    k = frozen(root)
    r = Path(root) / "phase13_2026-12-18"
    axes = pd.read_table(r / "competition/outputs/ppb36/axes.tsv")
    np.testing.assert_array_equal(axes.t, np.arange(TARGETS))
    base = Path(root) / "phase14_2026-12-19" / "fusion"
    with np.load(base / "general34.npz") as wide:
        f, selected = _source_metadata(root, wide)
    with np.load(k / "combined_anchor.npz") as z:
        f.update(
            q=z["q"], t=z["t"], source=z["head"], first=z["member"], sort=z["order"]
        )
    path = (
        default_location(root).parent / "development_anchor.npz"
        if anchor is None
        else anchor
    )
    if anchor is None and not path.is_file():
        rebuild_anchor(root)
    with np.load(path, allow_pickle=False) as z:
        for name in ("leader", "front", "prior", "initial"):
            f[name] = z[name]
    for field, name in (("measured", "measured"), ("record", "recorded")):
        f[field] = read(k / "decision/stacked" / name / "pred.npz", "score")
    bio = np.load(k.parent / "biological/dev_offsets.npy", mmap_mode="r")
    f.update(bio=bio[:, 0], guard=bio[:, 3])
    views = {"chem": [], "drug": []}
    for era in ("all", "early"):
        with np.load(k / "joint/shared" / era / "pred1.npz") as data:
            keys = data["names"].tolist()
            raw = data["score"]
            for field, column in (("chem", "select"), ("drug", "response")):
                views[field].append(raw[:, keys.index(column)].copy())
    f.update({k: np.concatenate(v) for k, v in views.items()})
    f["article"] = softmax(read(k / "heads/source.npz", "score"), axis=1)[:, 1]
    pos, neg, src, support = _labels(root, axes, selected)
    with np.load(k / "support/neighbours.npz") as split:
        batch = Candidates.build(
            f,
            cohort=(src == 2).astype(np.int32),
            fold=split["folds"],
            groups=split["group"],
        )
    if len(batch) != 21856 or np.count_nonzero(src == 2) != 3532:
        raise ValueError("Expected the original 23 and ChEMBL 34 development cohorts")
    if history is None:
        eligible = axes.both.to_numpy(dtype=bool)
        history = History.build(
            batch, pos, neg, eligible, support, make_graphs(root, eligible)
        )
    else:
        np.testing.assert_array_equal(history.fp, batch.fp)
        np.testing.assert_array_equal(history.fold, batch.fold)
        np.testing.assert_array_equal(history.group, batch.group)
    return batch, history, src


def native_search(path):
    """Optional locally built C++ accelerator for large batches."""
    lib = ctypes.CDLL(str(Path(path).resolve()))
    kernel = lib.nearest
    kernel.argtypes = [ctypes.c_int] * 2 + [ctypes.c_void_p] * 19
    kernel.restype = ctypes.c_int

    def run(batch, history, counts, order, coef, pair):
        profile = profiles(history.broad, history.general, dense=True)
        a, b = pair
        values = [
            batch.fp,
            history.fp,
            counts,
            history.counts,
            batch.group,
            history.group,
            batch.fold,
            history.fold,
            batch.bank,
            history.bank,
            order,
            coef,
            profile,
            a.ids,
            a.morgan,
            a.views,
            b.ids,
            b.morgan,
            b.views,
        ]
        values[:13] = [np.ascontiguousarray(v) for v in values[:13]]
        if any(not v.flags.c_contiguous for v in values[13:]):
            raise ValueError("Non-contiguous result array")
        if any(v.dtype != np.int32 for v in values[4:11]) or order.shape != (
            len(batch),
            16,
        ):
            raise ValueError("Incompatible integer arrays")
        code = kernel(len(batch), len(history), *(v.ctypes.data for v in values))
        if code:
            raise ValueError(f"Insufficient eligible donors at row {code - 1}")

    return run
