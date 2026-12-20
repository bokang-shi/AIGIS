"""Portable AIGIS. Emit the same feature vector for a nominated protein and a blinded assay probe."""

from ._location import OUTPUTS
from ._location import PH12
from ._location import PH13
from functools import lru_cache
from scipy.special import expit
from scipy.special import log_expit
from scipy.special import softmax
import numpy as np

R = PH13

E = PH12

O = OUTPUTS

PORT = O / "portable"

T = 2637

N = 96

KIND = ("cb", "expand")


def read0(f):
    with np.load(f) as z:
        return dict(z)


def banks(era):
    return ["B", "C", "P21" if era else "P23"]


@lru_cache(None)
def molecules(k):
    m = read0(R / "analogues" / "indices" / (k + ".npz"))["observations"]
    m = m[np.argsort(m[:, 0], kind="stable")].astype("i4")
    n = np.bincount(m[:, 0])
    p = np.cumsum(n) - n
    assert n.min() > 0 and (m[:, 2] < T).all()
    return n, p, m


@lru_cache(None)
def observations(kind, era):
    c = np.zeros((3, 2, T), "i4")
    for k in banks(era)[: 2 if kind == "cb" else 3]:
        i, j, t, y = molecules(k)[2].T
        np.add.at(c, (j, 1 - y, t), 1)
    return c


def gi():
    from .space14 import ax

    return ax.global_id.to_numpy()


def graph(w, k=12):
    np.fill_diagonal(w, 0)
    ix = np.argpartition(-w, k, axis=1)[:, :k]
    v = np.take_along_axis(w, ix, axis=1).clip(0, 1)
    return ix.astype("i4"), v.astype("f")


@lru_cache(None)
def protein():
    # Physical, functional and homology connections use only protein descriptors.
    with np.load(E / "wide_views/biological.npz") as h:
        assert np.array_equal(h["idx"], gi())
        geom = np.maximum(
            np.maximum(h["seq"], h["family"] * 0.85), h["esm"].clip(0) ** 2
        )
        func = np.maximum(np.maximum(h["mf"], h["pathway"] * 0.68), h["physical"])
        return [graph(w) for w in [geom, func]]


def neural(z, c):
    a = z[:, :2].copy()
    o = z[:, 2:4].copy()
    r = z[:, 4:6].copy()
    seen = c.sum(1) == 0
    a[:, c[:2, 0] == 0] = -100
    o[:, seen[:2]] = -100
    r[:, seen[:2]] = 0
    b = softmax(0.60 * a + 0.40 * (o + log_expit(r)), axis=2)
    w = softmax(o, axis=2) * expit(-r)
    g = softmax(np.where(seen[None, 2], -100.0, z[:, 6]), axis=1)
    p = (b.sum(1) + g) / 3
    return dict(
        aff=b[:, 0],
        inh=b[:, 1],
        broad=g,
        avg=p,
        wa=w[:, 0],
        wi=w[:, 1],
        weak=w.mean(1),
        ra=r[:, 0],
        ri=r[:, 1],
        occa=softmax(o[:, 0], axis=1),
        occi=softmax(o[:, 1], axis=1),
    )


def local(name, z):
    n, k = z["index"].shape
    count, start, m = molecules(name)
    i = z["index"].ravel()
    assert i.min() >= 0
    deg = count[i]
    j = np.repeat(np.arange(len(i)), deg)
    m0 = m[np.arange(len(j)) + (start[i] - np.cumsum(deg) + deg)[j]]
    q = j // k
    idx = q * T + m0[:, 2]
    pos = m0[:, 3] == 1
    h = z["sim"].ravel()[j]
    dr = h - z["sim"][q, 0]
    wt = deg[j].astype("f") ** -0.50

    def sum0(w):
        return np.bincount(idx, weights=w, minlength=n * T).astype("f").reshape(n, T)

    def peak(keep):
        a = np.zeros(n * T, "f")
        np.maximum.at(a, idx[keep], h[keep])
        return a.reshape(n, T)

    s = np.exp(14 * dr)
    u = np.exp(36 * dr) * wt
    mass = sum0(wt * s)
    support = sum0(s * wt * pos)
    sharp = sum0(u * pos)
    out = dict(
        peak=peak(pos),
        soft=support,
        hard=sharp,
        count=sum0(pos),
        rank=sum0(pos * wt / (j % k + 1)),
    )
    if name != "B":
        out.update(
            wpeak=peak(~pos),
            wsoft=(mass - support).clip(0),
            whard=sum0(u * (~pos)),
            contrast=(2 * support - mass) / (mass + 0.25),
        )
        for branch in range(2):
            b = m0[:, 1] == branch
            act = sum0(wt * s * pos * b)
            obs = sum0(wt * s * b)
            out[["ki", "ic"][branch]] = (2 * act - obs) / (obs + 0.25)
    return out


def uv(p):
    return p / (p.sum(axis=1, keepdims=True) + 1.0e-12)


def logp(x):
    return np.log(x.clip(1e-14))


def select96(y):
    ix = np.argpartition(-y, N, axis=1)[:, :N]
    vals = np.take_along_axis(y, ix, axis=1)
    return np.take_along_axis(ix, np.lexsort((gi()[ix], -vals), axis=1), axis=1)


def rows(kind, early, logits, hits, q, t):
    assert kind in KIND
    c = observations(kind, early)
    groups = ["B", "C"] if kind == "cb" else banks(early)
    entries = [
        neural(logits[g], c)
        for g in (["cb"] if kind == "cb" else ["expanded", "fastdecision"])
    ]
    net = (
        entries[0]
        if len(entries) == 1
        else {k: 0.5 * (entries[0][k] + entries[1][k]) for k in entries[0]}
    )
    loc = {k: local(k, hits[k]) for k in groups}
    px = net["avg"]
    weak = net["weak"]
    support = sum(v["soft"] for v in loc.values())
    sharp = sum(v["hard"] for v in loc.values())
    # Remove duplicate votes within a source via the reference ligand table. Multiple sources are retained.
    close = uv(sharp)
    smooth = uv(support)
    prior = 0.57 * px + 0.18 * smooth + 0.25 * close
    negative = sum(v["wsoft"] for k, v in loc.items() if k != "B")
    ni = select96(prior)
    n = len(ni)
    i = np.r_[np.repeat(np.arange(n), N), q].astype("i4")
    j = np.r_[ni.ravel(), t].astype("i4")
    feat = {}

    def add(k, x):
        assert x.shape == i.shape, k
        feat[k] = x

    def get(x):
        return x[i, j]

    def mol(k, p):
        val = get(p)
        add(k, logp(val))
        add("mclarity_" + k, p.max(1)[i])
        add("mspread_" + k, -(p * logp(p)).sum(1)[i])

    mol("m_center", px)
    for key, p in net.items():
        if key == "avg":
            continue
        add("m_" + key, get(p) if key in ("ri", "ra") else logp(get(p)))
    if len(entries) == 2:
        for key in ("avg", "weak", "aff", "inh", "broad"):
            add("x_" + key, logp(get(entries[1][key])) - logp(get(entries[0][key])))
    add("m_num", logp(get(px)) - logp(get(weak) + 0.001))
    for k, x in enumerate(c.reshape(-1, T)[[0, 1, 2, 3, 4]]):
        add(f"p_n{k}", np.log1p(x[j].astype("f")))
    add("p_base", np.log((c[:2, 0, j].sum(0) + 0.75) / (c[:2, 1, j].sum(0) + 0.75)))
    for k in groups:
        a = hits[k]["sim"]
        src = k[0]
        for key, d in loc[k].items():
            add(src + "_" + key, get(d))
        for l in [0, 3, 31, 127]:
            add("q_" + src + str(l), a[i, l])
        add("q_" + src + "r2", hits[k]["tanimoto"][i])
        add(src + "_distance", get(loc[k]["peak"]) - a[i, 0])
    add("l_soft", get(smooth))
    add("l_sharp", get(close))
    add("l_agree", get(support) / (get(support) + get(negative) + 0.25))
    add("l_any", np.maximum.reduce([get(g["peak"]) for g in loc.values()]))
    add("l_initial", logp(get(prior)))
    add("l_intersect", (px * smooth).sum(1)[i])
    add("l_conflict", (px * uv(negative)).sum(1)[i])
    add("l_pressure", logp(get(uv(negative))))
    for tag, (ids, w) in zip("hf", protein()):
        v = ids[j]
        x = w[j]
        add(tag + "_mass", x.sum(1))
        add(tag + "_num", (x > 0.45).sum(1))
        w3 = x**3

        def neighbors(a):
            return a[i[:, None], v]

        for nm, p in [
            ("drug", px),
            ("weak", weak),
            ("local", smooth),
            ("low", uv(negative)),
        ]:
            r = w3 * neighbors(p)
            add(tag + "_" + nm + "a", np.max(r, axis=1))
            add(tag + "_" + nm + "s", r.sum(1))
        act = neighbors(px)
        neg = neighbors(weak)
        b = (act - neg) / (act + neg + 0.0003)
        add(tag + "_adv", np.sum(b * w3, 1) / (np.sum(w3, 1) + 0.05))
        add(tag + "_pos", np.max(b * w3, 1))
        add(tag + "_neg", np.min(b * w3, 1))
        add(tag + "_novel", np.max(w3 * neighbors(px) / (1 + neighbors(support)), 1))
    # Computing these for queries never accesses a measurement, even via its position.
    f = np.stack(list(feat.values()), axis=1).astype("f")
    assert np.isfinite(f).all()
    return (
        ni.astype("i2"),
        np.array(list(feat)),
        f[: n * N].reshape(n, N, -1),
        f[n * N :],
    )
