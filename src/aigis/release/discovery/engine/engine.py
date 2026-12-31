import numpy as np
import pandas as pd
from scipy import sparse as sp
from features import T
from ranking import protein, support, scale

ARMS = ["chem", "graph", "protein", "null"]
BUDGET = 256
GRAPH = ["nbi", "li_graph", "ease10", "measured_nbi", "activity_contrast"]
SIGN = [
    "graph_followup",
    "graph_measured",
    "signed_flow",
    "signed_density",
    "followup_active",
    "conditional",
    "followup_conditional",
    "followup_exposure",
    "graph_signed",
    "graph_exposure",
]
PEAKS = [
    "seq",
    "esm",
    "pfam",
    "family",
    "domain_esm",
    "structure",
    "pocket",
    "physical",
    "biogrid",
    "complex",
    "coexpression",
    "pathway",
    "mf",
    "bp",
    "direct_pathway",
]
SHUF = 421341


def reassign(z, seed=SHUF):
    p = support(z)
    allowed = np.isin(np.arange(T), z["eligible"])
    rng = np.random.default_rng(seed + int(z["cut"]))
    strata = np.floor(np.log2(1 + p)).astype("i4") + 100 * allowed
    index = np.arange(T)
    for h in np.unique(strata):
        i = np.flatnonzero(strata == h)
        index[i] = rng.permutation(i)
    np.testing.assert_equal(strata[index], strata)
    return index


def rr(x, mask, positive=True):
    """A reciprocal with equal treatment of tied zeros. No rank evidence for a zero."""
    o = np.argsort(np.where(mask, np.inf, -x), axis=1, kind="stable")
    q = np.zeros(x.shape, "f")
    np.put_along_axis(q, o, 1.0 / (np.arange(o.shape[1], dtype="f") + 1), axis=1)
    return np.where((x <= 0 if positive else False) | mask, 0.0, q)


def top(x, mask, pop, k):
    order = np.argsort(-pop, kind="stable")
    xx = x[:, order]
    out = order[np.argsort(np.where(mask[:, order], np.inf, -xx), axis=1, kind="stable")[:, :k]]
    assert not np.take_along_axis(mask, out, 1).any()
    return out.astype("i2")


def projections(z, name, p=None):
    # Clean sequence operators have no self delivery.
    v = protein(name)
    if p is not None:
        v = v[p][:, p]
    e = z["eligible"]
    b = v[:, e].toarray()
    q = z["prior_active"]
    # Terms use the relative specificity of an edge at the donor and the receiver.
    np.flatnonzero(q.any(0) | z["prior_weak"].any(0))
    peak = np.zeros((len(q), len(e)), "f")
    weak = np.zeros_like(peak)
    for out, h in [(peak, q), (weak, z["prior_weak"])]:
        row, col = np.where(h)
        groups = np.bincount(row, minlength=len(q))
        ptr = np.r_[0, groups.cumsum()]
        nz = np.flatnonzero(groups)
        for i in range(0, len(nz), 256):
            t = nz[i : i + 256]
            lo = ptr[t[0]]
            hi = ptr[t[-1] + 1]
            out[t] = np.maximum.reduceat(b[col[lo:hi]], ptr[t] - lo, axis=0)
    return peak, weak, v


def norm(x):
    return x / np.maximum(1e-15, x.sum(1, keepdims=True))


def biological(z, shuffled, links=None):
    a = z["eligible"]
    p = reassign(z) if shuffled else None
    for name in links or PEAKS:
        x, w, v = projections(z, name, p)
        yield "max_" + name, x
        if name in ("seq", "esm", "family", "structure", "pocket", "domain_esm", "mf", "physical"):
            yield "weak_" + name, w
        if name in ("seq", "esm", "structure", "physical", "family", "pocket"):
            a1 = v.power(2)
            tot = np.asarray(a1.sum(1)).ravel()
            dest = np.asarray(a1.sum(0)).ravel()
            # Specific edge from unusual anchor. Direct and second-hop, both directions.
            a1 = (a1.multiply(1.0 / (tot[:, None] + 0.001) ** 0.65)).tocsr()
            inbound = sp.csr_matrix(z["prior_active"], dtype="f") @ a1
            yield "walk_" + name, inbound[:, a].toarray()
            if name in ("seq", "family", "physical", "structure"):
                yield "second_" + name, (inbound @ a1[:, a]).toarray()
            yield "retrieval_" + name, x / (0.01 + dest[None, a]) ** 0.4


def anchors(z):
    g = z["hist_g"]
    t = z["hist_t"]
    y = z["hist_y"]
    q = pd.Index(z["g"]).get_indexer(g)
    age = z["cut"] - z["hist_year"]
    rec = z["cut"] - z["hist_upper"]
    h = q >= 0
    pop = support(z)
    n = len(z["g"])
    freq = support(z, None)

    def count(cond):
        return np.bincount(t[cond], minlength=T).astype("f")

    def frac(cond, prior=0.5):
        return (count(cond) + 4 * prior) / (freq + 4)

    def by_query(m):
        return np.bincount(q[m & h], minlength=n).astype("f")

    def maxq(v, valid):
        z_ = np.zeros(n, "f")
        np.maximum.at(z_, q[h & valid], v[h & valid])
        return z_

    def minq(v, valid):
        z_ = np.full(n, 1e7, "f")
        np.minimum.at(z_, q[h & valid], v[h & valid])
        z_[z_ > 1e6] = -1
        return z_

    def maxt(v, m):
        z_ = np.zeros(T, "f")
        np.maximum.at(z_, t[m], v[m])
        return z_

    act = y == 1
    newer = rec < 4
    recent = (age < 4) & act
    aff = (z["hist_endpoint"] & 3) > 0
    patent = np.isin(z["hist_source"], [1, 4])
    power = np.nan_to_num(z["hist_strength"], nan=6.0).clip(0, 13)
    np.bincount(np.unique(g, return_inverse=True)[1].ravel())
    starts = np.r_[0, np.flatnonzero(np.diff(g) != 0) + 1]
    lengths = np.diff(np.r_[starts, len(g)])
    rich = np.repeat(lengths >= 5, lengths)
    a = pop
    w = freq - pop
    target = dict(
        pop=pop,
        total=freq,
        weak_n=w,
        rate=(pop + 3) / (freq + 6),
        age=maxt(age, h | ~h),
        reach=count(rich),
        recent_a=count(recent),
        new_frac=frac(newer),
        journal_a=count(~patent & act),
        pat_frac=frac(patent),
        affinity_a=count(aff & act),
        affinity_frac=frac(aff),
        strong=count((power >= 7.5) & act),
        best=maxt(power, act),
        recent_rate=(count(newer & act) + 3) / (count(newer) + 6),
        recent_enrich=(count(newer & act) + 1) / (a + 3),
        lonely=count(~rich & act),
    )
    active = z["prior_active"].sum(1)
    weak = z["prior_weak"].sum(1)
    query = dict(
        nanchor=active,
        nweak=weak,
        nblock=z["blocked"].sum(1),
        recent=by_query(newer & act),
        max_age=maxq(age, act),
        min_age=minq(rec, act),
        high=maxq(power, act),
        low=minq(power, act),
        pat=by_query(patent & act),
        aff=by_query(aff & act),
        large=maxq(pop[t], act),
        small=minq(pop[t], act),
        outside=z["prior_active"][:, z["eligible"]].sum(1),
    )
    return target, query


def priority(z, chem, graph, signed):
    """Bounded proposal budgets. No label-aware or target-forcing union."""
    a = z["eligible"]
    mask = z["blocked"][:, a]
    len(mask)
    pop = support(z)[a]
    sc = lambda x, p=1: scale(x, mask, p)
    c = 0.6 * sc(chem["wide_local"]) + 0.4 * sc(chem["all_peak"], 14)
    blend = 0.36 * c + 0.14 * sc(chem["link_conditional"])
    g = blend + 0.25 * sc(graph["li_graph"]) + 0.25 * sc(signed["graph_followup"])
    b = blend + 0.25 * sc(graph["li_seq"]) + 0.25 * sc(signed["sequence_followup"])
    f = {"chem": c, "graph": g, "protein": b}
    # No satellite in the graph-only budget may use a protein operator.
    c0 = (
        0.40 * sc(chem["all_peak"], 9)
        + 0.25 * sc(chem["all_r2peak"], 8)
        + 0.18 * sc(chem["vote8"])
        + 0.07 * sc(chem["all_weak"], 10)
        + 0.10 * sc(np.broadcast_to(np.sqrt(pop), mask.shape))
    )
    g0 = (
        0.31 * c0
        + 0.24 * sc(signed["graph_measured"])
        + 0.20 * sc(graph["nbi"])
        + 0.11 * sc(signed["followup_active"])
        + 0.14 * sc(graph["measured_nbi"])
    )
    proposal = {"chem": 0.45 * c + 0.55 * c0, "graph": 0.40 * g + 0.60 * g0}
    # A matched, explicit, no-fitted-weight reassignment for learning.
    for arm in ("protein", "null"):
        p = reassign(z) if arm == "null" else None
        s, _, _ = projections(z, "seq", p)
        e, _, _ = projections(z, "esm", p)
        t, _, _ = projections(z, "structure", p)
        u, _, _ = projections(z, "pocket", p)
        r, _, _ = projections(z, "physical", p)
        a1 = sc(s, 1.75)
        e1 = sc(e, 6)
        b0 = 0.32 * a1 + 0.32 * e1 + 0.14 * sc(t, 6) + 0.12 * sc(u, 6) + 0.10 * sc(r, 3)
        f["anchor_" + arm] = 0.7 * g + 0.3 * b0
        proposal[arm] = 0.67 * proposal["graph"] + 0.33 * b0
    # Ensure baseline is present on each matched pathway, including masked top 20.
    # Real vs reassigned anchor nomination uses the same chemistry/graph base.
    orders = {}
    for arm in ARMS:
        seed = c if arm == "chem" else g
        leader = top(seed, mask, pop, 26)
        score = proposal[arm].copy()
        np.put_along_axis(score, leader, 2.0 + 1.0 / (1 + np.arange(26)), 1)
        orders[arm] = top(score, mask, pop, BUDGET)
    return orders, f


def merge(orders, t):
    rows = []
    ix = {k: [] for k in orders}
    for i in range(len(orders["chem"])):
        keep = np.unique(np.concatenate([o[i] for o in orders.values()]))
        rows.append(keep)
        for k, v in orders.items():
            ix[k].append(np.searchsorted(keep, v[i]))
    col = np.concatenate(rows)
    ptr = np.r_[0, np.cumsum([len(v) for v in rows])]
    row = np.repeat(np.arange(len(rows)), np.diff(ptr))
    assert (col >= 0).all() and (col < t).all()
    lookup = {k: (np.array(v) + ptr[:-1, None]).astype("i4") for k, v in ix.items()}
    for k, v in lookup.items():
        np.testing.assert_equal(col[v], orders[k])
    return row, col, ptr, lookup
