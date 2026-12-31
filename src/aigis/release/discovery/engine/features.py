import numpy as np
from aigis.fusion._features import wide_nn
from aigis.phase17.ligands import profile_link as link
from scipy import sparse as sp

T = 2637


def binary(g, t, n):
    M = sp.csr_matrix((np.ones(len(t), "f"), (g, t)), shape=(n, T))
    assert M.nnz == len(t)
    return M


def norm(x, axis=1):
    return x / np.maximum(x.sum(axis=axis, keepdims=True), 1e-12)


def normal(x):
    return x / np.maximum(x.max(1, keepdims=True), 1e-8)


def axis_hist(z, m):
    n = len(m["donors"])
    r = np.searchsorted(m["donors"], z["hist_g"])
    t = z["hist_t"]
    y = z["hist_y"] == 1
    assert (
        np.array_equal(m["donors"][r], z["hist_g"])
        and not (m["donors"][m["wide_id"]] == z["g"][:, None]).any()
    )
    return r, t, y, binary(r[y], t[y], n), binary(r[~y], t[~y], n)


def stock(z, m, pos, neg):
    q = z["g"]
    axis = z["eligible"]
    profile = z["prior_active"]
    bank = dict(
        support=np.asarray(pos.sum(0)).ravel(),
        positive_ptr=pos.indptr,
        positive_index=pos.indices,
        negative_ptr=neg.indptr,
        negative_index=neg.indices,
    )
    ix = m["wide_id"][:, :192]
    sim = m["wide_sim"][:, :192]
    hits = dict(index=np.c_[ix, m["r2_id"][:, :32]], sim=np.c_[sim, m["r2_sim"][:, :32]])
    # Exact release aggregation, with new (as-of) binary reference rather than static signed bank.
    native = wide_nn(hits, bank)
    out = {
        f"wide_{k}": v[:, axis]
        for k, v in native.items()
        if k in ["peak", "mass", "sharp", "nearest", "local", "weak", "weak_mass", "morgan"]
    }
    del native
    degrees = profile.sum(1)
    fields = ["mass", "conditional", "cooccurrence", "correlation", "covariance", "log_evidence", "overlap"]
    for k in fields:
        out["link_" + k] = np.zeros((len(q), len(axis)), "f")
    # Historical representative group is the series key. Conditional and mass use no outcome-derived series map.
    series = m["donors"]
    for width in np.unique(degrees):
        if width == 0:
            continue
        rows = np.flatnonzero(degrees == width)
        for lo in range(0, len(rows), 64):
            rr = rows[lo : lo + 64]
            known = np.where(profile[rr])[1].reshape(len(rr), int(width))
            for start in range(0, len(axis), 600):
                sel = axis[start : start + 600]
                candidates = np.broadcast_to(sel, (len(rr), len(sel)))
                diag = link.profile_link(
                    pos,
                    ix[rr],
                    sim[rr],
                    series,
                    candidates,
                    known,
                    importance=np.ones_like(known, "f"),
                    batch=64,
                )
                for k in fields:
                    out["link_" + k][rr, start : start + len(sel)] = diag[:, :, link.COLUMNS.index(k)]
    return out


def edge_max(rows, cols, val, n):
    target = np.zeros((n, T), "f")
    np.maximum.at(target, (rows, cols), val)
    return target


def links(z, m, r, t, y, pos, neg):
    """Direct, signed and anchor-compatible chemical witnesses without synthetic negatives."""
    n = len(z["g"])
    a = z["eligible"]
    q = z["prior_active"]
    b = z["prior_weak"]
    hit = m["wide_id"]
    sim = m["wide_sim"]
    out = {}
    index = r.argsort(kind="stable")
    ptr = np.r_[0, np.bincount(r, minlength=len(m["donors"])).cumsum()]
    flat = hit.ravel()
    lengths = np.diff(ptr)[flat]
    ids = np.repeat(np.arange(len(flat)), lengths)
    edges = index[(ptr[flat] - np.cumsum(lengths) + lengths)[ids] + np.arange(len(ids))]
    i, j = np.divmod(ids, hit.shape[1])
    v = sim[i, j]
    target = t[edges]
    act = y[edges]
    # Count only co-history information at the query's masked anchors.
    degree = np.diff(pos.indptr)[flat]
    qpos = q[i, target]
    qneg = b[i, target]
    tag = np.bincount(ids, act & qpos, minlength=len(flat)).astype("f")
    mismatch = np.bincount(ids, (act & qneg) | (~act & qpos), minlength=len(flat)).astype("f")
    shared_weak = np.bincount(ids, ~act & qneg, minlength=len(flat)).astype("f")

    def maxchan(key, contrib, measure=act):
        out[key] = edge_max(i[measure], target[measure], contrib[measure], n)[:, a]

    def aggregate(key, weight):
        return np.bincount(i * T + target, weight, minlength=n * T).reshape(n, T)[:, a].astype("f")

    maxchan("co_peak", v, act & (tag[ids] > 0))
    maxchan("co_counter", v, ~act & (tag[ids] > 0))
    maxchan("co_clean", v, act & (tag[ids] > 0) & (mismatch[ids] == 0))
    maxchan("conflict_peak", v, act & (mismatch[ids] > 0))
    maxchan("weak_anchor", v, act & (shared_weak[ids] > 0))
    maxchan("affinity", v, act & ((z["hist_endpoint"][edges] & 3) > 0))
    maxchan("inhibition", v, act & ((z["hist_endpoint"][edges] & 4) > 0))
    maxchan("last3", v, act & (z["hist_upper"][edges] >= z["cut"] - 2))
    maxchan("recent", v, act & (z["hist_upper"][edges] >= z["cut"] - 5))
    maxchan("patent", v, act & np.isin(z["hist_source"][edges], [1, 4]))
    p = np.nan_to_num(z["hist_strength"][edges], nan=6.0, posinf=6.0, neginf=6.0)
    maxchan("potency", v * np.clip(1.0 + (p - 6.0) * 0.09, 0.4, 1.36))
    # Excluding the query from donor retrieval does not drop the anchor itself from its historical profile.
    agreement = tag[ids] / np.sqrt(np.maximum(1, degree[ids]) * np.maximum(q.sum(1)[i], 1))
    maxchan("similar_profile", agreement.astype("f"))
    for temp in [8, 25]:
        wt = np.exp(temp * (v - sim[i, 0])) / np.maximum(1, degree[ids]) ** 0.52
        v0 = aggregate("all", wt * act)
        m0 = aggregate("weak", wt * ~act)
        v1 = aggregate("co", wt * act * (0.02 + agreement) / (1 + mismatch[ids]))
        m1 = aggregate("co_neg", wt * ~act * (0.02 + agreement) / (1 + mismatch[ids]))
        out["vote" + str(temp)] = v0
        out["weak" + str(temp)] = m0
        out["co" + str(temp)] = v1
        out["co_weak" + str(temp)] = m1
        out["active_rate" + str(temp)] = (v0 + 0.005) / (v0 + m0 + 0.01)
    return out
