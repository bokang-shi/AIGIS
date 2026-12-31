from signals import signals
import numpy as np
from prepare import SIZE
from signals import csr, stable_top, best

"""Outcome-free nomination on the full Reviewed axis. Query-dependent competition."""
K = 384
BATCH = 60
BUDGETS = {
    "chem_signed": 90,
    "coactive": 78,
    "conditional": 60,
    "chem_profile": 120,
    "biology": 88,
    "sequence": 36,
    "esm": 38,
    "family": 34,
    "pocket": 16,
    "network": 24,
    "function": 20,
    "pathway": 16,
    "joint_evidence": 100,
    "bio_support": 70,
}


def stable_ranks(x):
    order = np.argsort(-x, axis=1, kind="stable")
    result = np.empty(order.shape, "f")
    np.put_along_axis(result, order, np.arange(order.shape[1], dtype="f")[None, :] + 1, axis=1)
    return result


def nominate(h, recipes, blocked):
    n = len(blocked)
    vote = np.zeros((n, SIZE), "f4")
    baseline = np.zeros_like(vote)
    for name, k in BUDGETS.items():
        top = stable_top(recipes[name], blocked, h.tie, k)
        idx = np.arange(n)[:, None]
        weight = (1 - np.arange(k, dtype="f") / (k + 36)) ** 0.85
        vote[idx, top] += weight[None, :]
        if name in ("chem_signed", "coactive", "conditional", "chem_profile"):
            baseline[idx, top] += weight[None, :]
    # Reserve a floor of chemical + historical nominees for a matched ablation.
    combined = vote + 1.8 * baseline + 0.05 * h.hot
    candidates = stable_top(combined, blocked, h.tie, K)
    return candidates


def normalized_profile(h, q):
    anchor = h.anchors[q]
    donor = h.positive
    mass = anchor.getnnz(axis=1).clip(1).astype("f")
    donor_size = donor.getnnz(axis=1).clip(1).astype("f")
    overlap = (anchor @ donor.T).tocoo()
    keep = h.qid[q[overlap.row]] != overlap.col
    qr, dr = overlap.row[keep], overlap.col[keep]
    sim = overlap.data[keep] * 2 / (mass[qr] + donor_size[dr])
    matrix = csr(qr, dr, sim**2, (len(q), len(h.groups)))
    agree = (matrix @ donor).toarray()
    weak = (matrix @ h.weak).toarray()
    return agree, weak


def anchor_map(h, q, t, kind):
    """Time, support and concentration of co-assay evidence."""
    seed = h.anchors[q]
    s = np.log1p(h.supp)
    n = seed.getnnz(axis=1)
    avg = (seed @ s) / n
    high = np.maximum.reduceat(s[seed.indices], seed.indptr[:-1])
    low = np.minimum.reduceat(s[seed.indices], seed.indptr[:-1])
    return avg, high, low


def add_features(h, k, q, t, raw, co, bio, recipes):
    len(q)
    parts = {}

    def append(name, values, rank=False):
        if values.ndim == 1:
            a = np.broadcast_to(values[:, None], t.shape)
        elif values.shape == t.shape:
            a = values
        else:
            a = best(values, t)
        assert np.isfinite(a).all()
        parts[name] = a.astype("f4", copy=False)
        if rank:
            r = stable_ranks(a)
            # Exact zeros have no order. Give them one shared score.
            parts[name + "_rank"] = np.where(a > 0, np.log1p(r), np.float32(7.0))

    append("q_nearest", h.nearest[q])
    append("q_tenth", h.sim[q, 1, 9])
    append("q_hundred", h.sim[q, 1, 99])
    append("q_drop", h.sim[q, 1, 0] - h.sim[q, 1, 35])
    append("p_positive", h.supp[t])
    append("p_weak", h.wn[t])
    append("p_recent", h.century[t])
    append("p_fraction", h.ratio[t])
    append("p_momentum", h.effective[t])
    append("p_population", recipes["pop"], True)
    for name, v in raw.items():
        append("c_" + name, v, name in ("best", "active_focused", "active_mean", "short", "maxweak"))
    append("c_signed", recipes["chem_signed"], True)
    append("c_selective", raw["best"] - raw["maxweak"])
    append("c_near", best(raw["best"], t) / np.maximum(0.05, h.nearest[q, None]))
    append("c_potency_mean", best(raw["potency"], t) / (best(raw["active_focused"], t) + 1.0e-4))
    append("c_rare", best(raw["active_focused"], t) / np.power(h.supp[t] + 1, 0.4))
    append("h_anchors", h.na[q])
    append("h_inactive", h.nw[q])
    append("h_measured", h.measured[q])
    append("h_history", int(h.z["cut"]) - h.anchor_yr[q])
    for name, v in co.items():
        append("h_" + name, v, name in ("co_raw", "co_contrast", "co_measure"))
    agree, miss = normalized_profile(h, q)
    append("h_overlap", agree, True)
    append("h_mismatch", miss)
    append("h_contrast", (agree + 0.5) / (agree + miss + 1))
    append("h_conditional", recipes["conditional"], True)
    append("h_linear", recipes["chem_profile"], True)
    avg, hi, lo = anchor_map(h, q, t, "support")
    append("h_anchor_average", avg)
    append("h_anchor_high", hi)
    append("h_anchor_low", lo)
    append("h_relative_pop", h.freq[t] - avg[:, None])
    # Historical weak anchors provide a separate pharmacological control.
    if h.nw[q].sum():
        ww = h.query_weak[q]
        append("h_weak_to_active", (ww @ h.co).toarray())
        append("h_weak_to_weak", (ww @ h.cow).toarray())
    else:
        append("h_weak_to_active", np.zeros_like(t))
        append("h_weak_to_weak", np.zeros_like(t))
    for name, v in bio.items():
        append(
            "b_" + name,
            v,
            name
            in (
                "sequence",
                "esm",
                "fusion",
                "family",
                "network",
                "structural",
                "context",
                "function",
                "esm_cavity",
            ),
        )
    append("b_supported", recipes["bio_support"], True)
    append("b_hybrid", recipes["joint_evidence"], True)
    append(
        "b_contacts",
        sum(
            (best(bio[mod], t) > 0.52).astype("f")
            for mod in ["esm", "family", "region", "network", "function", "pathway", "esm_cavity"]
        ),
    )
    append("b_gap", best(bio["fusion"], t) - best(bio["fusion"], t).max(1, keepdims=True))
    return parts


def generate(h, k, block=BATCH):
    for i in range(0, h.Q, block):
        q = np.arange(i, min(i + block, h.Q))
        blocked = h.block[q].toarray() > 0
        raw, co, bio, recipes = signals(h, k, q)
        t = nominate(h, recipes, blocked)
        parts = add_features(h, k, q, t, raw, co, bio, recipes)
        fields = list(parts)
        x = np.stack(list(parts.values()), axis=2).astype("f4")
        assert np.isfinite(x).all()
        del raw, co, bio, recipes, parts
        yield q, t, fields, x
