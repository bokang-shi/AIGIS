"""Cross-source and held-scaffold ranking experiment. No competitor scores or outcomes used."""

from .combine import label23
from .combine import load23
from .space14 import D0
from .space14 import F
from .space14 import W
from .space14 import ax
from .space14 import read
from scipy.sparse import csr_matrix
import numpy as np
import pandas as pd


def label34():
    d = read(D0 / "general34.npz")
    ids = d.pop("ids")
    # General has a later reference horizon. These unmatched-vintage cases test routing only.
    pos = np.load(F / "split.npz")["dev"][ids]
    z = read(W / "table.npz", ["ids", "t", "q", "key"])
    ids = pd.Index(ax.target).get_indexer(z["ids"])
    dest = ids[z["t"]]
    ok = dest >= 0
    y = csr_matrix(
        (np.ones(ok.sum(), "i1"), (z["q"][ok], dest[ok])), shape=(len(z["key"]), 2637)
    )[pos].tocsr()
    weak = read(W / "weak.npz", ["t", "q"])
    dst = ids[weak["t"]]
    sel = dst >= 0
    w = csr_matrix(
        (np.ones(sel.sum(), "i1"), (weak["q"][sel], dst[sel])),
        shape=(len(z["key"]), 2637),
    )[pos]
    sc = np.load(W / "parts.npz")["sc"][pos]
    assert np.diff(y.indptr).min() > 0 and y.data.max() == 1
    return d, dict(
        y=y,
        w=w,
        sample=np.ones(len(pos), bool),
        origin=np.repeat("public_dev", len(pos)),
        doc=sc,
        scaf=sc,
    )


def input_data():
    p, t = load23(), label23()
    a, z = label34()
    m = {k: np.concatenate([p[k], a[k]]) for k in p}
    from scipy.sparse import vstack

    task = {k: vstack([t[k], z[k]]).tocsr() for k in ["y", "w"]}
    task.update({k: np.r_[t[k], z[k]] for k in ["sample", "origin"]})
    task["group"] = np.concatenate([t["doc"].astype(str), z["doc"].astype(str)])
    return m, task
