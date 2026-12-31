"""Build history operators once, then score each submitted parent."""

import numpy as np
from base import clean_sequence, compress_rows
import graphs as gr
import methods as me
from features import axis_hist, stock, links, T
from engine import SIGN
from readframe import Frame

from scipy import sparse as sp
from scipy.linalg import solve


class Operators:
    """Collapse and fit on donors once, project an arbitrary profile afterwards."""

    def __init__(self, z, registry=False):
        g = z["hist_g"]
        t = z["hist_t"]
        a = z["hist_y"] == 1
        e = z["eligible"]
        self.e = e
        cut = int(z["cut"])
        x = compress_rows(g[a], t[a])
        all_ = compress_rows(g, t)
        base = gr.relation_terms(x)
        active = base["count"]
        inv = np.divide(1.0, active, out=np.zeros_like(active), where=active > 0)
        self.inv = np.sqrt(inv)
        self.d = gr.gram(x.X, x.weight / np.diff(x.X.indptr))
        self.nbi = base["nbi"]
        self.v = gr.empty_diagonal(gr.gram(base["T"], x.weight))
        hits = np.flatnonzero(active > 0)
        h = gr.gram(x.X, x.weight)[hits][:, hits].toarray()
        h.flat[:: len(h) + 1] += 10.0
        w = solve(h, np.eye(len(hits)), assume_a="pos", check_finite=False)
        w = w / (-w.diagonal()[None, :])
        np.fill_diagonal(w, 0.0)
        self.e0 = np.isin(e, hits)
        self.ease = w[:, np.searchsorted(hits, e[self.e0])]
        self.hits = hits
        del h, w
        views = clean_sequence()
        P = views["seq"]
        early = views["updated"] <= cut
        perm = gr.degree_permutation(active, gr.SEED + cut + (10000 if registry else 0))
        self.kernels = dict(
            seq=gr.trim(P, 0.04),
            permuted=gr.trim(P, 0.04)[perm][:, perm],
            at_cut=gr.trim(P * early[:, None] * early[None, :], 0.04),
            esm=gr.trim(views["esm"], 0.75),
        )
        del P, views
        terms = {
            "left": base["L"],
            "right": base["R"],
            **{k: base["T"] @ v for k, v in self.kernels.items()},
        }
        sets = {
            "li_graph": ["left", "right"],
            "li_seq": ["left", "right", "seq"],
            "li_reassigned": ["left", "right", "permuted"],
            "li_vintage": ["left", "right", "at_cut"],
            "li_esm": ["left", "right", "esm"],
            "li_both": ["left", "right", "seq", "esm"],
        }
        K, b = gr.weighted_fit(terms, x.weight, x.X)
        self.weights = {}
        for k, keys in sets.items():
            j = [list(terms).index(x) for x in keys]
            self.weights[k] = dict(zip(keys, gr.simplex(K[np.ix_(j, j)], b[j])))
        del base, terms
        r = all_.X
        count = np.asarray(r.T @ all_.weight).ravel()
        rc = np.divide(1.0, count, out=np.zeros_like(count), where=count > 0)
        self.measured = gr.scale(gr.gram(r, all_.weight / np.diff(r.indptr)), rc)
        del x, r, all_
        # Measured exposure and signed response with a lead-lag component.
        lo = np.r_[0, np.flatnonzero(np.diff(g) != 0) + 1, len(g)]
        X = sp.csr_matrix((np.ones(len(g), "f"), t.astype("i4"), lo), shape=(len(lo) - 1, T))
        A = sp.csr_matrix((a.astype("f"), t.astype("i4"), lo.copy()), shape=X.shape)
        A.eliminate_zeros()
        u = sp.hstack([A, (X - A).tocsr()], format="csr")
        self.rate = (np.asarray(A.sum(0)).ravel() + 2.0) / (np.asarray(X.sum(0)).ravel() + 4.0)
        div = 1.0 / np.diff(lo).astype("f")
        self.fwd = (
            me.nonself((u.T @ gr.scale(X, div)).tocsr()),
            me.nonself((u.T @ gr.scale(A, div)).tocsr()),
        )
        m, y, self.lag_info = me.dated_edges(z, X)
        self.late = (m, y)
        self.cnt = 1.0 / np.maximum(1.0, np.asarray(u.sum(0)).ravel())
        self.meta = dict(weights=self.weights, lag=self.lag_info, rows=len(g), groups=len(lo) - 1, cut=cut)

    def operate(self, z):
        e = self.e
        np.testing.assert_equal(e, z["eligible"])
        p = sp.csr_matrix(z["prior_active"], dtype="d")
        w = sp.csr_matrix(z["prior_weak"], dtype="d")
        assert (np.diff(p.indptr) > 0).all() and (p.multiply(w)).nnz == 0
        m = p + w
        score = {}

        def project(v):
            return v[:, e].toarray().astype("f")

        score["nbi"] = project(p @ self.nbi)
        ease = np.zeros((len(z["g"]), len(e)), "f")
        ease[:, self.e0] = p[:, self.hits] @ self.ease
        score["ease10"] = ease
        score["measured_nbi"] = project(m @ self.measured)
        diff = (p @ self.measured[:, e]).toarray()
        score["activity_contrast"] = (
            np.log1p(100.0 * score["nbi"].astype("d")) - np.log1p(100.0 * diff)
        ).astype("f")
        left = gr.scale(p, 1.0 / np.sqrt(np.diff(p.indptr)))
        right = gr.scale(p, self.inv, axis=1)
        terms = dict(left=left @ self.d - left, right=right @ self.v)
        terms.update({k: right @ v for k, v in self.kernels.items()})
        for k, wt in self.weights.items():
            y = np.zeros(score["nbi"].shape, "d")
            for f, a in wt.items():
                y += a * terms[f][:, e].toarray()
            score[k] = y.astype("f")
        plus = me.weighted_average(p.astype("f"), w.astype("f"))

        def calc(v):
            return (plus @ v[:, e]).toarray().astype("f")

        def summarize(mm):
            all_, pos = mm
            density = calc(gr.scale(all_, self.cnt))
            conditional = (calc(pos) + 4.0 * self.rate[None, e]) / (calc(all_) + 4.0)
            return density, conditional, density * conditional

        density, response, flux = summarize(self.fwd)
        lag, lc, lflow = summarize(self.late)
        signed = dict(
            signed_density=density,
            conditional=response,
            signed_flow=flux,
            followup_exposure=lag,
            followup_conditional=lc,
            followup_active=lflow,
        )
        anchor = (z["prior_active"] | z["prior_weak"])[:, e]

        def normalize(x):
            u = np.where(anchor, 0.0, x)
            return u / np.maximum(1.0e-16, u.sum(1, keepdims=True))

        joint = normalize(flux)
        delay = normalize(lflow)
        exposure = normalize(score["measured_nbi"])
        for key, key2 in [
            ("li_graph", "graph"),
            ("li_seq", "sequence"),
            ("li_reassigned", "reassigned"),
            ("li_vintage", "vintage"),
        ]:
            s = normalize(score[key])
            if key2 in ("graph", "sequence"):
                signed[key2 + "_exposure"] = 0.70 * s + 0.30 * normalize(density)
                signed[key2 + "_signed"] = 0.70 * s + 0.30 * joint
                signed[key2 + "_measured"] = 0.70 * s + 0.30 * exposure
            signed[key2 + "_followup"] = 0.60 * s + 0.25 * joint + 0.15 * delay
        keys = SIGN + ["sequence_measured", "sequence_followup", "vintage_followup", "reassigned_followup"]
        return score, {k: signed[k] for k in keys}


class Live(Frame):
    """Transient frame. No persistent cube is built for query cohorts or software requests."""

    def __init__(self, ids, values):
        self.ids = ids
        self.values = values
        self.n = len(ids["g"])
        self.width = ids["protein"].shape[1]
        self.i = np.arange(self.n)[:, None]
        self.features = {k: dict(names=sorted(n for n in values if n[0] == k)) for k in "cpgbsm"}
        self._blocks = {}

    def load(self, k):
        if k not in self._blocks:
            self._blocks[k] = np.column_stack([self.values[j] for j in self.features[k]["names"]])
        return self._blocks[k]

    def get(self, name, arm):
        return self.values[name][self.ids[arm]]

    def data(self, mode, arm, ix=None, selection=None):
        keys = [
            n
            for c in self.schema(mode)
            for n in self.features[c]["names"]
            if selection is None or n in selection
        ]
        if selection is not None:
            assert selection == keys
        addr = self.ids[arm].ravel()
        if ix is not None:
            addr = addr[ix]
        v = np.empty((len(addr), len(keys)), "f", order="F")
        for j, k in enumerate(keys):
            v[:, j] = self.values[k][addr]
        assert np.isfinite(v).all()
        return keys, v


def chemistry(z, m):
    assert np.array_equal(m["g"], z["g"]) and np.array_equal(m["i"], z["i"])
    r, t, y, p, n = axis_hist(z, m)
    scores = stock(z, m, p, n)
    scores.update(links(z, m, r, t, y, p, n))
    scores.update({f"all_{k}": m[k][:, z["eligible"]] for k in ["peak", "weak", "r2peak", "r2weak"]})
    scores["nearest"] = m["wide_sim"][:, 0]
    scores["r2"] = m["r2_sim"][:, 0]
    return scores
