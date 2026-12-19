"""Build ranking features from molecular predictions and four reference indices.

W is the broad association index. B covers human target records, C covers
assay endpoints, and P23 adds patent records. Column names are part of the
frozen model contract. A query supplies only its molecular structure.
"""

import numpy as np
from scipy.special import softmax, log_expit


def norm(a):
    return a / a.sum(axis=1, keepdims=True).clip(1.0e-25)


def log(a):
    return np.log(a.clip(1.0e-24))


def rank(x):
    j = np.argsort(-x, axis=1, kind="stable")
    r = np.empty_like(j, dtype="i2")
    r[np.arange(len(r))[:, None], j] = np.arange(1, j.shape[1] + 1)
    return r


def molecular(logits, counts):
    # The wide classifiers include non-human targets. Normalise before mapping back to human proteins.
    lp = []
    rates = []
    observed = []
    primary = []
    inactive = counts <= 0
    for z in logits:
        a = z[:, 0]
        if z.shape[1] == 3:
            a, o, r = z[:, 0], z[:, 1], z[:, 2]
            primary.append(a)
            observed.append(o)
            rates.append(r)
            a = 0.60 * a + 0.40 * (o + log_expit(r))
        lp.append(np.where(inactive, -1.0e3, a))
    u = np.stack(lp)
    p = softmax(u, axis=2)
    neural = 0.65 * p.mean(0) + 0.35 * softmax(u.mean(0), axis=1)
    return dict(
        neural=neural,
        disagreement=u.std(0),
        margin=np.mean(rates, axis=0),
        exposure=softmax(np.where(inactive, -1.0e3, np.mean(observed, 0)), axis=1),
        direct=softmax(np.where(inactive, -1.0e3, np.mean(primary, 0)), axis=1),
    )


def general(raw, axis):
    counts = axis["chembl"] + axis["patent"]
    observed = np.where(counts.sum(1) > 0, raw[:, 2:4], -100.0)
    active = np.where(counts[:, 0] > 0, raw[:, :2], -100.0)
    resp = np.where(counts.sum(1) > 0, raw[:, 4:6], 0.0)
    endpoint = softmax(0.60 * active + 0.40 * (observed + log_expit(resp)), axis=2)
    mass = softmax(np.where(axis["broad"] > 0, raw[:, 6], -100.0), axis=1)
    avg = (endpoint[:, 0] + endpoint[:, 1] + mass) / 3.0
    return dict(
        general=avg,
        affinity=endpoint[:, 0],
        inhibition=endpoint[:, 1],
        broad=mass,
        interest=softmax(observed, axis=2).mean(1),
        conditional=resp.mean(1),
        combined=resp.max(1),
    )


def neighbourhood(ids, sim, bank, prefix, nt, detail=False):
    """Distribute each neighbour's vote over its annotated targets using row offsets."""
    n, k = ids.shape
    idx = ids.ravel()
    p = bank[prefix + "ptr"]
    cnt = p[idx + 1] - p[idx]
    j = np.repeat(np.arange(len(idx)), cnt)
    c = bank[prefix + "index"][(p[idx] - np.cumsum(cnt) + cnt)[j] + np.arange(len(j))]
    i = j // k
    rr = j % k
    gap = sim[i, rr] - sim[i, 0]
    h = sim[i, rr]
    site = i * nt + c
    scale = cnt[j].astype("f")

    def scatter(a):
        return np.bincount(site, a, minlength=n * nt).astype("f").reshape(n, nt)

    high = np.zeros(n * nt, "f")
    np.maximum.at(high, site, h)
    high = high.reshape(n, nt)
    mass = norm(scatter(np.exp(13.0 * gap) / np.sqrt(scale)))
    sharp = norm(scatter(np.exp(41.0 * gap) / scale**0.85))
    if detail:
        inv = norm(scatter(1.0 / ((rr + 1) * np.sqrt(scale))))
        return dict(peak=high, mass=mass, sharp=sharp, nearest=inv, raw=scatter(np.exp(23.0 * gap)))
    return dict(peak=high, mass=mass, sharp=sharp)


def wide_nn(hits, bank):
    ids = hits["index"]
    s = hits["sim"]
    nt = len(bank["support"])
    d = neighbourhood(ids[:, :192], s[:, :192], bank, "positive_", nt, True)
    # Radius-two fingerprint search is a different ordering from the five-view average.
    j = ids[:, 192:]
    sim = s[:, 192:]
    ind = j.ravel()
    p = bank["positive_ptr"]
    cnt = p[ind + 1] - p[ind]
    pair = np.repeat(np.arange(len(ind)), cnt)
    cls = bank["positive_index"][(p[ind] - np.cumsum(cnt) + cnt)[pair] + np.arange(len(pair))]
    q = pair // j.shape[1]
    g = sim[q, pair % j.shape[1]] - sim[q, 0]
    ec = (
        np.bincount(
            q * nt + cls, np.exp(25.0 * g) / cnt[pair].astype("f") ** 0.6, minlength=len(j) * nt
        )
        .astype("f")
        .reshape(len(j), nt)
    )
    d["morgan"] = norm(ec)
    d["local"] = (
        0.34 * d["sharp"]
        + 0.29 * d["mass"]
        + 0.19 * d["nearest"]
        + 0.12 * d["morgan"]
        + 0.06 * norm(d["peak"] ** 13.0)
    )
    neg = neighbourhood(ids[:, :192], s[:, :192], bank, "negative_", nt)
    d.update(weak=neg["peak"], weak_mass=neg["mass"])
    return d


def candidates(wide, rc, hits, banks, axis, nt=64, *, details=False):
    """Return the full nomination order and features for the first nt distinct proteins."""
    n = len(rc["general"])
    nprot = len(axis["broad"])
    i = np.arange(n)[:, None]
    bt = banks["W"]
    pos = bt["map"]
    idx = pos.clip(0)
    eligible = (pos >= 0) & (bt["support"][idx] > 0)

    def reduce_human(x):
        return np.where(eligible, x[:, idx], 0.0)

    basic = wide_nn(hits["W"], bt)
    mix = 0.52 * wide["neural"] + 0.48 * basic["local"]
    w = {k: reduce_human(s) for k, s in {**wide, **basic, "hybrid": mix}.items()}
    aux = {}
    for k in ["B", "C", "P23"]:
        z = hits[k]
        for label in ("positive_",) if k == "B" else ("positive_", "negative_"):
            a = neighbourhood(z["index"], z["sim"], banks[k], label, nprot)
            name = k + ("_pos" if label == "positive_" else "_neg")
            aux[name] = a["peak"]
            aux[name + "_sum"] = 0.35 * a["mass"] + 0.65 * a["sharp"]
    local = aux["B_pos_sum"] + 0.68 * aux["C_pos_sum"] + 0.65 * aux["P23_pos_sum"]
    gg = 0.58 * rc["general"] + 0.42 * norm(local)
    wh = w["hybrid"]
    top = np.maximum.reduce([aux["B_pos"], aux["C_pos"], aux["P23_pos"]])
    ra = rank(wh)
    rb = rank(gg)
    rg = rank(rc["general"])
    best = np.minimum(np.minimum(ra, rb), rg)
    sortkey = best.astype("i4") * (3 * nprot + 1) + ra + rb + rg
    proposals = np.argsort(sortkey, axis=1, kind="stable")
    chosen = proposals[:, :nt]
    u = {}

    def at(z):
        if z.ndim == 1:
            return np.broadcast_to(z[chosen], chosen.shape)
        if z.shape[1] == 1:
            return np.broadcast_to(z, chosen.shape)
        return z[i, chosen]

    def emit(key, z):
        u[key] = at(z).astype("f")

    def mass(key, z, r=None):
        v = log(z)
        emit(key, v)
        emit(key + "_gap", v - v.max(1, keepdims=True))
        emit(key + "_top", v.max(1, keepdims=True))
        emit(key + "_rank", rank(z) if r is None else r)

    mass("wide", wh, ra)
    mass("general", rc["general"], rg)
    mass("mixed", gg, rb)
    mass("wide_deep", w["neural"])
    mass("wide_local", w["local"])
    mass("lg", local)
    for name in ["peak", "weak", "margin", "disagreement"]:
        emit("wide_" + name, w[name])
    for key in ["exposure", "direct", "sharp", "mass", "morgan", "weak_mass", "nearest", "raw"]:
        emit("wide_" + key, log(w[key]))
    for key in ["affinity", "inhibition", "broad", "interest"]:
        emit("general_" + key, log(rc[key]))
    for key in ["conditional", "combined"]:
        emit("general_" + key, rc[key])
    for key, val in aux.items():
        emit(key, log(val) if key.endswith("_sum") else val)
    for k, z in hits.items():
        emit(k + "_distance", z["sim"][:, :1])
        emit(k + "_crowding", z["sim"][:, :1] - z["sim"][:, 63:64])
    emit("peak", top)
    emit("excess", log(w["direct"]) - log(w["exposure"]))
    emit("overlap", np.minimum(norm(wh), rc["general"]).sum(1, keepdims=True))
    emit("local_gap", log(rc["general"]) - log(gg))
    emit("agreement", np.sum((ra <= 10) & (rb <= 10), axis=1, keepdims=True))
    emit("best_rank", best)
    emit("pooled_rank", ra + rb + rg)
    emit("rank_ratio", np.log((ra + 1.0) / (rb + 1.0)))
    emit("potential", np.log1p(axis["broad"]))
    emit("observed", np.log1p(axis["chembl"].sum((0, 1))))
    emit("patent", np.log1p(axis["patent"].sum((0, 1))))
    emit("support", np.where(eligible, bt["support"][idx], 0))
    emit("available", eligible)
    for k in ["C", "P23"]:
        emit(k + "_contrast", aux[k + "_pos"] - aux[k + "_neg"])
        emit(k + "_present", np.maximum(aux[k + "_pos"], aux[k + "_neg"]))
    emit("wide_contrast", w["peak"] - w["weak"])
    emit(
        "profile", np.maximum.reduce([aux["C_pos"] - aux["C_neg"], aux["P23_pos"] - aux["P23_neg"]])
    )
    # A soft molecular vote across plausible other targets. Self-edges are zeroed at export.
    anchor = 0.55 * norm(wh) + 0.45 * gg
    ids = np.argsort(-anchor, axis=1, kind="stable")[:, :12]
    weight = norm(anchor[i, ids])[:, None, :]
    chem = 0.35 * rc["conditional"] + 0.35 * w["margin"] + 2.5 * (w["peak"] - w["weak"])
    for name, graph in banks.get("links", {}).items():
        sim = graph[ids[:, None, :], chosen[:, :, None]]
        z = weight * sim
        h = z.sum(2)
        delta = at(chem)[:, :, None] - chem[i, ids][:, None, :]
        u[name + "_link"] = h
        u[name + "_max"] = sim.max(2)
        u[name + "_delta"] = (z * np.tanh(0.6 * delta)).sum(2) / (0.08 + h)
    result = proposals, np.stack(list(u.values()), 2).astype("f"), list(u)
    if not details:
        return result
    return (*result, {
        "broad_rank": np.where(eligible, ra, 0),
        "general_rank": rg,
        "closest_active": np.maximum(top, w["peak"]),
        "broad_records": np.where(eligible, bt["support"][idx], 0),
    })
