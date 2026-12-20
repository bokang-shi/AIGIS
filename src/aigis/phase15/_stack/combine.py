"""Develop cross-view ranking on historical development queries. All candidate scores are functions of predicted quantities only."""

from .space14 import D0
from .space14 import O
from .space14 import R
from .space14 import W
from .space14 import common
from .space14 import read
from .space14 import two
from scipy.sparse import csr_matrix
import numpy as np
import pandas as pd

GO = "aigis_expand"

BO = "wide_rank"

BN = ["wide_rank", "wide_fixed", "wide_hybrid", "wide_deep"]

GN = [
    "aigis_expand",
    "fixed_expand",
    "rc6_replay",
    "expand_local",
    "aigis_cb",
    "cb_replay",
]


def label23():
    d = pd.read_table(R / "banks/mask_23/records.tsv.gz")
    # A compound may be assayed twice and show activity in just one of the two endpoints.
    orig = d[d.t.isin(two)]
    rec = orig.groupby(["q", "t"], as_index=False).y.max()
    x = pd.read_table(O / "sets/23.tsv")
    assert np.array_equal(x.q, np.arange(len(x)))

    def mat(q, t):
        return csr_matrix((np.ones(len(q), "i1"), (q, t)), shape=(len(x), 2637))

    a = rec[rec.y == 1]
    w = rec[rec.y == 0]
    sa = orig[(orig.y == 1) & orig.sampled]
    reg = (
        d.groupby("q")
        .agg(doc=("doc", "first"), scaf=("scafcode", "first"))
        .reindex(x.q)
    )
    return dict(
        y=mat(a.q, a.t),
        w=mat(w.q, w.t),
        sample=np.isin(x.q, sa.q.unique()),
        origin=x.source.to_numpy(),
        doc=reg.doc.to_numpy(),
        scaf=reg.scaf.to_numpy(),
    )


def load23():
    p = read(D0 / "general23.npz")
    q = read(D0 / "broad23.npz")
    m = {k: q[k + "__both"][:, :30] for k in BN}
    m.update({k: p[k + "__both"][:, :30] for k in GN})
    for k in ["B", "C", "P23"]:
        f = np.load(R / "analogues/hits" / k / "23.npz")
        if "tanimoto" in f.files:
            u = f["tanimoto"]
        else:
            x = f["sim"][:, 0]
            u = x / (2.0 - x)
        m["dist" + k] = u
    m["distW"] = np.load(W / "hits/23/000000.npz")["nearest"]
    return m


def gethits(y, q, t):
    return y[q.ravel(), t.ravel()].A1.reshape(t.shape)


def fields(base, ii=None, k=18):
    """Union with deterministic ties. Shortlist all hypotheses in either top-k."""
    src = [BO, GO]
    if ii is not None:
        base = {n: u[ii] for n, u in base.items()}
    n = len(base[GO])
    g = base[GO]
    b = base[BO]
    qn = np.arange(n)[:, None]
    idx = np.c_[b[:, :k], g[:, :k]].copy()
    order = np.full((n, 2637), 54, "i1")
    order[qn, b] = np.arange(1, b.shape[1] + 1)
    duplicate = order[qn, g[:, :k]] <= k
    keep = np.ones(idx.shape, bool)
    keep[:, k:] = ~duplicate
    q, s = np.where(keep)
    x = idx[q, s]
    # sorted in query order
    u = {}

    def val(n, a):
        if a.shape == (nq,):
            a = a[q]
        u[n] = a.astype("f")

    nq = n
    for name, a in base.items():
        if name.startswith("dist"):
            val(name, a)
            continue
        order.fill(54)
        order[qn, a] = np.arange(1, a.shape[1] + 1)
        val(name, order[q, x])
        if name != BO:
            val("inter_" + name, ((order[qn, b[:, :10]] <= 10).sum(1)))
    val("inter3", (b[:, :3, None] == g[:, None, :3]).sum((1, 2)))
    val("same1", (b[:, 0] == g[:, 0]))
    ct = common()[x]
    val("prior", np.log1p(ct))
    a = u[BO]
    c = u[GO]
    for name, r in [
        ("best", np.minimum(a, c)),
        ("worst", np.maximum(a, c)),
        ("sum", a + c),
        ("vote", (1 / (0.5 + a) + 1 / (0.5 + c))),
        ("odds", np.log(a / c)),
        ("agreement", np.minimum(a, c) / np.maximum(a, c)),
    ]:
        val(name, r)
    for label, t in [("W", BN), ("G", GN), ("M", BN + GN)]:
        v = np.stack([u[e] for e in t if e in u])
        r = 1 / (v + 1)
        for name, z in [
            ("mean", r.mean(0)),
            ("var", r.std(0)),
            ("min", v.min(0)),
            ("confirmed", (v <= 10).sum(0)),
            ("second", np.sort(v, 0)[1]),
            ("median", np.median(v, axis=0)),
        ]:
            val(label + "_" + name, z)
    return q, x, u
