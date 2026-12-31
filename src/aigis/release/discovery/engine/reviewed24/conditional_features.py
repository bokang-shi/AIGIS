from prepare import SIZE
import numpy as np

"""Historical candidate-conditioning inputs for the existing full Reviewed pool.
The extractor is independent of all assessment responses. It reads signed history only.
"""
from signals import csr

CUTS = (2000, 2004, 2007, 2010, 2013, 2016, 2019, 2021, 2023)
N_SEEDS = 16
STRENGTH = ("sequence", "esm", "family", "region", "esm_cavity", "function", "network", "pathway")


def positive(x):
    x = x.tocsr()
    x.sum_duplicates()
    x.eliminate_zeros()
    x.data[:] = 1
    return x


def quant(v):
    order = np.argsort(-v, kind="stable")
    rank = np.empty(len(v), "f")
    rank[order] = np.arange(1, len(v) + 1)
    return np.where(v > 0, 1 / (2 + rank), 0)


def pool(x):
    if not x.shape[0]:
        return np.zeros(x.shape[1], "f")
    return x.max(0)


def subset(x, top=16):
    idx = np.flatnonzero(x > 0)
    if len(idx):
        idx = idx[np.argsort(-x[idx], kind="stable")[:top]]
        return idx, (x[idx] / x[idx[0]]).astype("f")
    return idx, np.zeros(0, "f")


class Prior:
    def __init__(self, z, chem, prior):
        self.z = z
        self.chem = chem
        self.ann, self.hub = prior[:2]
        self.groups = groups = chem["donor_groups"]
        self.n = len(z["g"])
        loc = np.searchsorted(groups, z["h_g"])
        np.testing.assert_array_equal(groups[loc], z["h_g"])
        target = z["h_row"]
        y = z["h_y"] == 1
        assert z["h_upper"].max() <= int(z["cut"])
        c = self.q = np.searchsorted(groups, z["g"])
        np.testing.assert_array_equal(groups[c], z["g"])
        np.testing.assert_array_equal(z["g"], chem["g"])
        assert not (c[:, None, None] == chem["idx"]).any()

        def matrix(data):
            return csr(loc, target, data, (len(groups), SIZE))

        self.y = matrix(y)
        self.w = matrix(~y)
        self.P = self.y.getnnz(axis=0).astype("f")
        self.W = self.w.getnnz(axis=0).astype("f")
        self.active_count = np.diff(self.y.indptr)
        self.weak_count = np.diff(self.w.indptr)
        self.degree = (1 + self.active_count + self.weak_count).astype("f")
        doc = z["h_doc"]
        if np.any(doc < 0):
            # Supplied human evidence is a query-level profile, never a historic publication.
            keep = doc >= 0
        else:
            keep = np.ones(len(doc), bool)
        historical = doc[keep]
        n = int(historical.max()) + 1
        labels = target[keep]
        sign = y[keep]
        a = positive(csr(historical, labels, sign, (n, SIZE)))
        w = positive(csr(historical, labels, ~sign, (n, SIZE)))
        self.docs = a.getnnz(axis=0).astype("f")
        self.wdocs = w.getnnz(axis=0).astype("f")
        doc_size = (1.0 + a.getnnz(axis=1) + w.getnnz(axis=1)).astype("f")
        diag = a.multiply((doc_size**-0.58)[:, None]).tocsr()
        self.la = (diag.T @ a).tocsr()
        self.lw = (diag.T @ w).tocsr()
        self.lm = (a.T @ (a + w)).tocsr()
        self.universe = (self.P + 1) ** 0.29
        latest = np.zeros(SIZE, "i2")
        np.maximum.at(latest, target[y], z["h_upper"][y])
        self.last = np.minimum(int(z["cut"]) - latest, 40)
        self.recency = matrix(np.exp((z["h_upper"] - int(z["cut"])) / 5.0) * y)
        self.nm = matrix(np.nan_to_num(z["h_px"].astype("f"), nan=6.5).clip(6, 11) * y)
        self.binding = matrix(y & (z["h_ep_mask"] & 3 > 0))
        self.active = self.y[c]
        self.weak = self.w[c]
        self.support = (self.P + 1) / (2 + self.P + self.W)
        self.doc_share = (self.docs + 1) / (self.P + 2)
        self.support_doc = (self.docs + 1) / (self.docs + self.wdocs + 2)
        self.quality = (
            (0.36 + 0.64 * self.ann)
            * (0.79 + 0.21 * self.hub)
            * (0.35 + 0.65 * (self.docs / (self.docs + 1)) ** 0.35)
        )

    def row(self, i, t, k):
        a = self.active[i].indices
        w = self.weak[i].indices
        assert not np.isin(t, np.r_[a, w]).any()
        ids = self.chem["idx"][i, 1]
        neigh = self.chem["sim"][i, 1]
        scaled = neigh / max(float(neigh[0]), 1.0e-8)
        p = self.y[ids]
        f = self.w[ids]
        degree = self.degree[ids]
        mass = scaled**10 / degree**0.58
        aa = p.T @ mass
        ww = f.T @ mass
        witnesses = aa * ((aa + 0.05) / (aa + ww + 0.10)) ** 0.75
        negative = ww * ((ww + 0.05) / (aa + ww + 0.10)) ** 0.75
        ix, pos = subset(witnesses / self.universe**0.58, N_SEEDS)
        jx, neg = subset(negative, N_SEEDS)
        mx = np.unique(np.r_[a, w, ix, jx])
        mapped = k.ptr[mx]
        valid = mapped >= 0
        lookup = np.full(SIZE, -1, "i4")
        lookup[mx] = np.arange(len(mx))

        def relation(name):
            x = np.zeros((len(mx), len(t)), "f")
            x[valid] = k.arr[name][mapped[valid, None], t[None, :]]
            return x

        seq, esm, dom, region, pocket, func, net, path = (relation(q) for q in STRENGTH)
        bio = 0.31 * seq + 0.22 * esm + 0.27 * dom + 0.11 * region + 0.09 * pocket
        ctx = 0.52 * func + 0.25 * net + 0.23 * path
        fusion = 0.79 * bio + 0.21 * ctx
        feats = {}

        def add(name, v, r=False):
            assert v.shape == t.shape and np.isfinite(v).all(), name
            feats[name] = v
            if r:
                feats[name + "_rank"] = quant(v)

        def maxscore(arr, rows, weights=None):
            values = arr[lookup[rows]]
            if weights is not None:
                values = values * weights[:, None] ** 0.40
            return pool(values)

        prior = self.ann[t]
        anchor = maxscore(fusion, a)
        chem = maxscore(fusion, ix, pos)
        weak = maxscore(fusion, w)
        rejected = maxscore(fusion, jx, neg)
        hybrid = (0.57 * anchor + 0.43 * chem) * prior
        co = 0.5 * (weak + rejected)
        add("z_annotation", prior)
        add("z_hub", self.hub[t])
        add("z_anchor", anchor * prior, True)
        add("z_positive", chem, True)
        add("z_weak", weak)
        add("z_chemical_weak", rejected)
        add("z_fusion", hybrid, True)
        add("z_agreement", np.sqrt(anchor * chem) * prior, True)
        add("z_difference", hybrid - 0.22 * co * prior, True)
        add("z_relative", np.log((0.03 + anchor) / (0.03 + weak)))
        add("z_chemical_relative", np.log((0.03 + chem) / (0.03 + rejected)))
        add("z_coverage", np.sum(fusion[lookup[a]] > 0.3, axis=0).astype("f"))
        add("z_source_count", np.sum(fusion[lookup[ix]] > 0.3, axis=0).astype("f"))
        add("z_active_structural", maxscore(bio, a))
        add("z_active_functional", maxscore(ctx, a))
        add("z_positive_structural", maxscore(bio, ix, pos), True)
        add("z_positive_functional", maxscore(ctx, ix, pos), True)
        add("z_quality", self.quality[t] * hybrid, True)
        add("d_docs", self.docs[t])
        add("d_weakdocs", self.wdocs[t])
        add("d_docshare", self.doc_share[t])
        add("d_fraction", self.support_doc[t])
        add("d_recency", self.last[t])

        # Label-based time-cut test opportunity. A scored target is never the query's self edge.
        def link(mat):
            return np.asarray(mat[a][:, t].sum(axis=0)).ravel()

        la = link(self.la)
        lw = link(self.lw)
        lm = link(self.lm)
        add("d_active", la, True)
        add("d_weak", lw)
        add("d_total", lm, True)
        add("d_contrast", la * (la + 0.1) / (la + lw + 0.2), True)
        add("d_corrected", la / (1 + self.docs[t]) ** 0.52, True)
        add("d_freq", aa[t], True)
        add("d_balanced", witnesses[t] / self.universe[t], True)
        add("d_neg", ww[t])
        add("d_rate", (aa[t] + 0.05) / (aa[t] + ww[t] + 0.10))
        # Condition chemical transfer on agreement with the known activity profile.
        cp = np.asarray(p[:, a].sum(1)).ravel()
        cn = np.asarray(f[:, a].sum(1)).ravel()
        wp = np.asarray(p[:, w].sum(1)).ravel()
        wn = np.asarray(f[:, w].sum(1)).ravel()
        total = cp + cn + wp + wn
        overlap = (cp + 0.45 * wn + 0.15) / (total + 0.45)
        evidence = mass * ((cp + 0.4 * wn) / degree**0.15) * overlap**0.6
        add("d_shared", p[:, t].T @ evidence, True)
        add("d_conflict", f[:, t].T @ evidence)
        add("d_potential", p[:, t].T @ (mass * (1 + total) ** 0.45), True)
        add("d_corroborated", p[:, t].T @ (mass * (cp + 0.1) / (cn + wp + 0.2)), True)
        add("d_binding", self.binding[ids][:, t].T @ mass)
        add("d_potency", self.nm[ids][:, t].T @ mass)
        add("d_recent", self.recency[ids][:, t].T @ mass, True)
        return list(feats), np.stack(list(feats.values()), axis=1).astype("f2")


def block(h, t, k):
    rows = []
    names = None
    for i in range(len(t)):
        n, v = h.row(i, t[i], k)
        if names is not None:
            assert n == names
        names = n
        rows.append(v)
    out = np.stack(rows)
    assert np.isfinite(out).all()
    return names, out
