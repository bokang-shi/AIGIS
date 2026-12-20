"""Joint fields for AIGIS on the broad human / non-human / assay release axis."""

from .broadbank import SPLIT
from .broadbank import T
from .broadbank import table0
from .broadcontext import more
from .broadlinks import meta
from .broadlinks import resources
from .broadlinks import transfer
from .broadmodel import load
from .broadmodel import score
from .datafiles import targets
from .portbank import E
from .portbank import gi
from .publicfit import ten
from functools import lru_cache
from torch.nn import functional as F
import numpy as np
import pandas as pd
import torch

K = 80


def top(z, k):
    h = np.argpartition(-z, k - 1, axis=1)[:, :k]
    y = np.arange(len(z))[:, None]
    return h[y, np.lexsort((h, -z[y, h]), axis=1)]


def norm(x):
    return x / x.sum(1, keepdims=True).clip(1.0e-25)


def log(x):
    return np.log(x.clip(1.0e-25))


def entropy(x):
    return -np.sum(x * log(x), 1, keepdims=True)


def fingerprint(ids, sim, a):
    n, k = ids.shape
    u = ids.ravel()
    off = a.indptr[u]
    end = a.indptr[u + 1]
    idx = np.repeat(np.arange(len(u)), end - off)
    cls = a.indices[(off - np.cumsum(end - off) + end - off)[idx] + np.arange(len(idx))]
    i = idx // k
    r = idx % k
    g = sim[i, r]
    w = g - sim[i, 0]
    s = i * T + cls
    return s, r, g, w, (end - off)[idx].astype("f")


def peak(s, h, n):
    z = np.zeros(n * T, "f")
    np.maximum.at(z, s, h)
    return z.reshape(n, T)


def add(s, y, n):
    return np.bincount(s, y, minlength=n * T).astype("f").reshape(n, T)


def primary(pair, a):
    ia = pair["index"][:, :192]
    input0 = pair["sim"][:, :192]
    n = len(ia)
    s, r, g, w, c = fingerprint(ia, input0, a)
    mu = add(s, np.exp(13.0 * w) / np.sqrt(c), n)
    al = add(s, np.exp(41.0 * w) / c**0.85, n)
    hi = peak(s, g, n)
    v = add(s, 1.0 / ((1 + r) * np.sqrt(c)), n)
    u = add(s, np.exp(23.0 * w), n)
    # Historical ECFP atom environments only, retrieved independently.
    se, re, ge, we, ce = fingerprint(pair["index"][:, 192:], pair["sim"][:, 192:], a)
    e = add(se, np.exp(25.0 * we) / ce**0.6, n)
    ec = peak(se, ge, n)
    return mu, al, hi, v, u, e, ec


def loadbank(era, keys):
    def single(k):
        name, seed = k.rsplit("_", 1)
        return load(era, name, int(seed))

    return {k: single(k) for k in keys}


@torch.no_grad()
def torchfields(x, models, count):
    u = ten(x)
    out = {}
    positive = {}
    margins = {}
    occ = {}
    unseen = ten(count <= 0)
    for k, net in models.items():
        value = net(u)
        z = score(value)
        z = z.masked_fill(unseen, -1000.0)
        out[k] = F.log_softmax(z, 1)
        if value.shape[1] == 3:
            positive[k] = F.log_softmax(value[:, 0].masked_fill(unseen, -1000.0), 1)
            occ[k] = F.log_softmax(value[:, 1].masked_fill(unseen, -1000.0), 1)
            margins[k] = value[:, 2]
    assert positive
    base = torch.stack(list(out.values()))
    p = base.exp()
    f = p.mean(0)
    g = F.softmax(base.mean(0), 1)
    nc = F.softmax(base.mean(0) * 1.6, 1)
    low = F.softmax(base.mean(0) * 0.62, 1)
    msk = torch.stack(list(positive.values()))
    meas = torch.stack(list(occ.values()))
    rate = torch.stack(list(margins.values()))
    z = dict(
        neural=0.65 * f + 0.35 * g,
        neural_max=p.amax(0),
        neural_min=p.amin(0),
        neural_avg=f,
        neural_geo=g,
        neural_sharp=nc,
        neural_smooth=low,
        neural_logdev=base.std(0, unbiased=False),
        neural_direct=F.softmax(msk.mean(0), 1),
        occ=F.softmax(meas.mean(0), 1),
        margin=rate.mean(0),
        margin_std=rate.std(0, unbiased=False),
        obs_logratio=msk.mean(0) - meas.mean(0),
        occ_composite=F.softmax(meas.mean(0) + F.logsigmoid(rate.mean(0)), 1),
    )
    return {k: v.cpu().numpy() for k, v in z.items()}, out


@lru_cache(1)
def coreids(era):
    z = np.load(SPLIT)
    s = z["sc"][z[era]]
    a = pd.factorize(s)[0].astype("i8")
    # Do not assume that two unrelated acyclic compounds belong to one analogue series.
    a[s == b""] = len(a) + np.flatnonzero(s == b"")
    return a


@lru_cache(1)
def structural():
    g = gi()
    m = targets()
    loc = pd.Index(m.target).get_indexer(table0()["ids"])
    assert np.array_equal(m.global_id, g)
    with np.load(E / "wide_views/biological.npz") as h:
        assert np.array_equal(g, h["idx"])
        seq = h["seq"].clip(0, 1).astype("f")
        sim = (
            np.maximum(seq, np.maximum(h["esm"] ** 2, 0.85 * h["family"]))
            .clip(0, 1)
            .astype("f")
        )
        func = np.maximum(h["mf"], 0.72 * h["pathway"]).clip(0, 1).astype("f")
    return loc, seq, sim, func


def amino(idx, top, values):
    loc, seq, sim, func = structural()
    lhs = loc[idx][:, :, None]
    rhs = loc[top][:, None, :]
    mask = (lhs >= 0) & (rhs >= 0) & (lhs != rhs)
    p = values[:, None, :] * mask
    norm = p / (p.sum(2, keepdims=True) + 0.001)
    out = {
        "protein_available": (lhs[:, :, 0] >= 0).astype("f"),
        "protein_donor": p.sum(2),
    }
    for name, x in [("seq", seq), ("similar", sim), ("function", func)]:
        g = x[lhs, rhs]
        out["protein_" + name] = (norm * g).sum(2)
        out["protein_" + name + "_peak"] = (mask * g).max(2)
    return out


def sample(era, ix, pair, s, r, g, w, prefix="series_"):
    # Effective corroboration from independent analogue series, leave a dominant series out.
    n, k = ix.shape
    m = np.full(n * T, -1, "i4")
    m[(np.arange(n) * T)[:, None] + ix] = np.arange(n * k).reshape(n, k)
    c = m[s]
    ok = c >= 0
    y = c[ok].astype("i8")
    row = y // k
    j = r[ok]
    a = coreids(era)[pair["index"][:, :192]]
    core = a[row, j]
    key = core + y * (2 * len(coreids(era)) + 1)
    keys, inv = np.unique(key, return_inverse=True)
    group = keys // (2 * len(coreids(era)) + 1)
    v = np.exp(20 * w[ok])
    mx = np.zeros(len(keys), "f")
    np.maximum.at(mx, inv, v)

    def total(z):
        return np.bincount(group, z, minlength=n * k).reshape(n, k).astype("f")

    def best(d, u):
        z = np.zeros(n * k, "f")
        np.maximum.at(z, d, u)
        return z.reshape(n, k)

    cnt = total(None)
    tot = total(mx)
    lev = best(group, mx)
    nearest = a[row, 0]
    largest = best(y, (core != nearest) * g[ok])
    match = best(y, (core == nearest) * g[ok])
    return {
        prefix + h: t
        for h, t in dict(
            groups=cnt,
            vote=tot,
            remainder=np.maximum(tot - lev, 0),
            effective=tot**2 / (total(mx**2) + 1.0e-7),
            outside=largest,
            same=match,
            gap=match - largest,
        ).items()
    }


def candidates(era, db, models, x, pair, base=False):
    a, w = db
    meta0, edge, rel, grp, org, kind = resources(era)
    count = meta0["active"]
    n = len(x)
    r0 = np.arange(n)[:, None]
    mu, al, hi, v, u, e, ec = primary(pair, a)
    local = (
        0.34 * norm(al)
        + 0.29 * norm(mu)
        + 0.19 * norm(v)
        + 0.12 * norm(e)
        + 0.06 * norm(hi**13.0)
    )
    fields, starts = torchfields(x, models, count)
    net = fields["neural"]
    hybrid = 0.52 * net + 0.48 * local
    idx = top(hybrid, K)
    assert (count[idx] > 0).all()

    def use(x):
        if x.shape == (n, K):
            return x
        if x.shape == (n, 1):
            return np.broadcast_to(x, (n, K))
        return x[r0, idx]

    cols = {}

    def emit(k, z):
        cols[k] = use(z)

    def several(v):
        for k, z in v.items():
            emit(k, z)

    several(fields)
    ti = ten(idx)
    tq = ten(r0)
    for k, b in starts.items():
        cols["model_" + k] = b[tq, ti].cpu().numpy()
        cols["strongest_" + k] = use(b.amax(1, keepdim=True).cpu().numpy())
    cols["prior_count"] = count[idx]
    cols["prior_weak"] = meta0["weak"][idx]
    cols["prior_rate"] = meta0["p"][idx]
    cols["human"] = (meta().ORGANISM.eq("Homo sapiens").values[idx]).astype("f")
    cols["single"] = (meta().TYPE.eq("SINGLE PROTEIN").values[idx]).astype("f")
    for k, z in dict(
        support=mu,
        sharp=al,
        peak=hi,
        rank=v,
        raw=u,
        morgan=e,
        ecfp=ec,
        local=local,
        hybrid=hybrid,
        deep=net,
    ).items():
        emit("knn_" + k, z)
        emit("knn_max_" + k, z.max(1, keepdims=True))
        emit("knn_sum_" + k, z.sum(1, keepdims=True))
        if k in ["local", "deep", "hybrid", "sharp", "support", "peak", "raw"]:
            emit("quality_" + k, use(z) / z.max(1, keepdims=True).clip(1.0e-20))
            emit("effective_" + k, entropy(norm(z)))
            emit("delta_" + k, use(z) - z.max(1, keepdims=True))
            emit("gap_" + k, log(use(z)) - log(z.max(1, keepdims=True)))
            emit("concentration_" + k, norm(z))
    for j in (0, 2, 7, 15, 31, 95, 191, 192, 207, 223):
        emit("similar_" + str(j), pair["sim"][:, j : j + 1])
    # Measurements never substitute for unknowns. Same neighbour lists for positive and weak transfer.
    c, r, h, b, _ = fingerprint(pair["index"][:, :192], pair["sim"][:, :192], a)
    w0, q, h0, b0, _ = fingerprint(pair["index"][:, :192], pair["sim"][:, :192], w)
    weak = peak(w0, h0, n)
    emit("w_high", weak)
    emit("w_delta", hi - weak)
    for power in [0, 12, 36]:
        x1 = use(add(c, np.exp(power * b), n))
        x0 = use(add(w0, np.exp(power * b0), n))
        total = x1 + x0
        for key, val in [
            ("a", x1),
            ("w", x0),
            ("obs", total),
            ("diff", (x1 - x0) / (total + 0.2)),
            ("odds", np.log((x1 + 0.1) / (x0 + 0.1))),
        ]:
            emit("w_" + str(power) + key, val)
    zeta = log(use(net)) - log(use(local))
    several(
        dict(
            oddsdiff=zeta,
            ln=log(use(net)),
            ll=log(use(local)),
            cross=np.minimum(net, local).sum(1, keepdims=True),
            concordance=(norm(mu) * net).sum(1, keepdims=True),
            prop=log(use(net)) - 0.28 * np.log(1.0 + count[idx]),
            prediction_order=np.broadcast_to(1.0 + np.arange(K), (n, K)),
        )
    )

    def conduct(z):
        j = top(z, 12)
        return j, z[r0, j]

    cols.update(
        transfer(era, idx, dict(bio=conduct(hybrid), observed=conduct(fields["occ"])))
    )
    cols.update(sample(era, idx, pair, c, r, h, b))
    cols.update(amino(idx, *conduct(hybrid)))
    if "views_7153" in models:
        cols.update(more(era, idx, pair, c, r, h, b, net, local))
    names = list(cols)
    x0 = np.stack([cols[key] for key in names], axis=-1).astype("f")
    if not np.isfinite(x0).all():
        raise ValueError([k for k, v0 in cols.items() if not np.isfinite(v0).all()])
    if base:
        return idx.astype("i2"), x0, names, hybrid
    return idx.astype("i2"), x0, names
