from paths24 import N
import csv
from dataclasses import dataclass
import hashlib
import numpy as np
from scipy import sparse as sp
from bio import load_legacy

T = 2637
SEED = 24031


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def clean_sequence():
    folder = N / "bio"
    legacy = (folder / "legacy.txt").read_text("ascii").splitlines()
    established = (folder / "established.txt").read_text("ascii").splitlines()
    with (folder / "proteins.tsv").open(encoding="utf8") as f:
        meta = {r["accession"]: r for r in csv.DictReader(f, delimiter="\t")}
    check(
        len(legacy) == T and all(int(meta[a]["legacy_index"]) == i for i, a in enumerate(legacy)),
        "Protein ID order",
    )
    valid = np.flatnonzero([int(meta[a]["established"]) for a in legacy])
    check([legacy[i] for i in valid] == established and len(valid) == 2117, "Established projection")
    group = np.array([int(meta[a]["sequence_group"]) for a in legacy])
    updates = np.array([int(meta[a]["sequence_update"][:4]) for a in legacy])
    views = load_legacy(folder, channels=["seq", "esm"], verify=True)
    same = group[:, None] == group
    seq = views["seq"].toarray().clip(0.0, 1.0)
    esm = views["esm"].toarray().clip(0.0, 1.0)
    seq[same] = 0.0
    esm[same] = 0.0
    check(np.allclose(seq, seq.T) and np.allclose(esm, esm.T), "Directional sequence mismatch")
    paths = ("legacy.txt", "established.txt", "proteins.tsv", "legacy.npz")
    return dict(
        seq=seq,
        esm=esm,
        updated=updates,
        group=group,
        eligible=valid,
        hashes={p: sha(folder / p) for p in paths},
    )


@dataclass
class Profiles:
    X: sp.csr_matrix
    weight: np.ndarray
    row: np.ndarray
    drugs: np.ndarray

    def ix(self, g):
        j = np.searchsorted(self.drugs, g)
        check(np.all(j < len(self.drugs)) and np.array_equal(self.drugs[j], g), "Missing history")
        return self.row[j]


def compress_rows(g, t, width=T):
    """Exact weighted compression by target set. No estimates from donor identity."""
    g = np.asarray(g)
    t = np.asarray(t)
    check(g.ndim == 1 and len(g) == len(t) and t.min() >= 0 and t.max() < width, "Pair range")
    order = np.lexsort((t, g))
    g = g[order]
    t = t[order].astype(np.int32)
    check(not np.any((g[1:] == g[:-1]) & (t[1:] == t[:-1])), "Duplicate historical pair")
    starts = np.r_[0, np.flatnonzero(g[1:] != g[:-1]) + 1]
    ends = np.r_[starts[1:], len(g)]
    groups = np.empty(len(starts), dtype=int)
    single = ends - starts == 1
    _, groups[single] = np.unique(t[starts[single]], return_inverse=True)
    # Singleton targets and longer byte keys cannot collide.
    offset = int(groups[single].max() + 1) if single.any() else 0
    table = {}
    for ix in np.flatnonzero(~single):
        tok = t[starts[ix] : ends[ix]].tobytes()
        groups[ix] = table.setdefault(tok, len(table) + offset)
    unique, first, counts = np.unique(groups, return_index=True, return_counts=True)
    check(np.array_equal(unique, np.arange(len(first))), "Bad grouped labels")
    all_x = sp.csr_matrix(
        (np.ones(len(t), dtype=np.float64), t, np.r_[starts, len(t)]), shape=(len(starts), width)
    )
    profiles = all_x[first].tocsr()
    check((profiles[groups] != all_x).nnz == 0, "Compression changed labels")
    return Profiles(profiles, counts.astype(float), groups, g[starts])
