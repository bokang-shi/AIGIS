import json
import numpy as np
from paths24 import sha
from prepare import SIZE, R, KEY, load

"""Application to known queries. This module reads historical evidence only."""
from scipy import sparse

MODS = (
    "sequence",
    "esm",
    "family",
    "region",
    "esm_cavity",
    "esm_cavity_control",
    "function",
    "network",
    "pathway",
)


def csr(i, j, v, shape):
    m = sparse.csr_matrix((np.asarray(v, dtype="f4"), (i, j)), shape=shape, dtype="f4")
    m.sum_duplicates()
    m.eliminate_zeros()
    m.sort_indices()
    return m


def normalize(x):
    return x / np.maximum(x.max(1, keepdims=True), 1.0e-8)


def stable_top(x, blocked, tie, k):
    """All values are finite, with a stable secondary priority in tie."""
    assert np.isfinite(x).all()
    work = np.where(blocked, -np.inf, x)
    # Sorting through the stable tie axis avoids arbitrary zero-padding at the boundary.
    # First partition, then fill boundary ties in fixed secondary order.
    m = len(work)
    threshold = np.partition(work, -k, axis=1)[:, -k]
    out = np.empty((m, k), "i4")
    for i in range(m):
        above = np.flatnonzero(work[i] > threshold[i])
        equal = tie[work[i, tie] == threshold[i]][: k - len(above)]
        above = above[np.lexsort((above, -work[i, above]))]
        out[i] = np.r_[above, equal]
    assert not np.take_along_axis(blocked, out, axis=1).any()
    return out


def best(x, idx):
    return np.take_along_axis(x, idx, axis=1)


def block_profile(link, seed):
    bins = np.floor(np.log2(link + 1)).astype(int)
    rng = np.random.default_rng(seed)
    perm = np.arange(SIZE, dtype="i4")
    for b in np.unique(bins):
        where = rng.permutation(np.flatnonzero(bins == b))
        perm[where] = np.roll(where, 1)
    return perm


class Historical:
    def __init__(self, z, chem, a):
        self.z = z
        self.a = a
        self.chem = chem
        self.groups = groups = chem["donor_groups"]
        self.Q = len(z["g"])
        assert np.array_equal(z["g"], chem["g"])
        ng = len(groups)
        self.hi = hi = np.searchsorted(groups, z["h_g"])
        np.testing.assert_array_equal(groups[hi], z["h_g"])
        assert z["h_upper"].max() <= int(z["cut"])
        if z["clock"].item() == "registry":
            assert z["h_availability"].max() <= int(z["cut"])
        shape = (ng, SIZE)
        h = z["h_row"]
        active = z["h_y"] == 1
        self.positive = pa = csr(hi, h, active, shape)
        self.weak = nw = csr(hi, h, ~active, shape)
        self.potent = csr(
            hi, h, np.where(active, np.nan_to_num(z["h_px"], nan=6.5).clip(6, 10) - 5, 0), shape
        )
        self.recent = csr(hi, h, np.where(active, np.exp((z["h_year"] - int(z["cut"])) / 6.0), 0), shape)
        self.obs = pa + nw
        self.qid = np.searchsorted(groups, z["g"])
        np.testing.assert_array_equal(groups[self.qid], z["g"])
        self.block = csr(z["blocked_q"], z["blocked_row"], np.ones(len(z["blocked_q"])), (self.Q, SIZE))
        assert (
            self.block.max() <= 1
            and (self.block.multiply(self.obs[self.qid])).nnz == self.obs[self.qid].nnz
        )
        self.anchors = pa[self.qid]
        assert (self.anchors.getnnz(axis=1) > 0).all()
        self.na = self.anchors.getnnz(axis=1)
        self.nw = nw[self.qid].getnnz(axis=1)
        self.measured = np.diff(self.block.indptr)
        self.supp = supp = pa.getnnz(axis=0).astype("f")
        self.wn = wn = nw.getnnz(axis=0).astype("f")
        self.ratio = (supp + 1) / (supp + wn + 2)
        self.freq = np.log1p(supp)
        self.tie = np.argsort(-supp, kind="stable")
        self.pop = 0.42 * np.log1p(supp) + 0.58 * np.log1p(supp * self.ratio)
        self.century = np.bincount(
            h, weights=np.where(active, np.exp((z["h_year"] - int(z["cut"])) / 4.0), 0), minlength=SIZE
        ).astype("f")
        self.scramble = block_profile(supp, 240119)
        mass = np.diff(self.obs.indptr).astype("f").clip(1)
        degree = mass ** (-0.75)
        source = pa.multiply(degree[:, None]).tocsr()
        self.co = (source.T @ pa).tocsr()
        self.cow = (source.T @ nw).tocsr()
        self.cos = pa.T @ pa
        self.coassay = self.co + self.cow
        self.neighbor = chem["idx"]
        self.sim = chem["sim"]
        assert not (self.neighbor == self.qid[:, None, None]).any()
        self.nearest = self.sim[:, 1, 0]
        self.anchor_yr = np.minimum.reduceat(z["h_year"], np.r_[0, 1 + np.flatnonzero(hi[1:] != hi[:-1])])[
            self.qid
        ]
        self.block_avg = np.diff(self.block.indptr)
        self.source_count = np.unique(h[active]).size
        self.docs = np.bincount(h, weights=active.astype(float), minlength=SIZE)
        self.query_positive = pa[self.qid]
        self.query_weak = nw[self.qid]
        self.hot = self.freq / self.freq.max().clip(1.0)
        self.effective = self.century / (supp + 1)
        self.periods = int(z["cut"])

    def co_signals(self, q):
        anchor = self.anchors[q]
        avail = (self.supp + 3) ** -0.5
        a = anchor.multiply(avail).tocsr()
        connect = (a @ self.co).toarray()
        miss = (a @ self.cow).toarray()
        domain = (a @ self.cos).toarray() * avail
        observed = (a @ self.coassay).toarray()
        # No own unmeasured edge exists in any of these products.
        strength = connect / (self.supp + 8) ** 0.24
        conditional = (connect + 0.03) / (connect + miss + 0.06)
        return dict(
            co=connect,
            co_weak=miss,
            co_raw=domain,
            co_measure=observed,
            co_contrast=strength * conditional,
            co_conditional=conditional,
        )

    def chemical_signals(self, q):
        output = {}
        nq = len(q)
        for j, name in enumerate(("mean", "focused")):
            sim = self.sim[q, j]
            neighbors = self.neighbor[q, j]
            rows = np.repeat(np.arange(nq), neighbors.shape[1])
            scale = (sim / (sim[:, :1].clip(1.0e-5))) ** 8
            w = csr(rows, neighbors.ravel(), scale.ravel(), (nq, len(self.groups)))
            a = (w @ self.positive).toarray()
            b = (w @ self.weak).toarray()
            output["active_" + name] = a
            output["weak_" + name] = b
            output["rate_" + name] = (a + 0.1) / (a + b + 0.2)
            if j == 1:
                output["potency"] = (w @ self.potent).toarray()
                output["recency"] = (w @ self.recent).toarray()
                for tag, map0 in [("best", self.positive), ("maxweak", self.weak)]:
                    edges = map0[neighbors.ravel()].tocoo()
                    qmax = np.zeros((nq, SIZE), "f4")
                    np.maximum.at(qmax, (rows[edges.row], edges.col), sim.ravel()[edges.row])
                    output[tag] = qmax
                split = csr(
                    rows,
                    neighbors.ravel(),
                    np.where(np.tile(np.arange(neighbors.shape[1]), nq) < 12, scale.ravel(), 0),
                    (nq, len(self.groups)),
                )
                output["short"] = (split @ self.positive).toarray()
        return output


class Kernels:
    def __init__(self, src=R / "kernels"):
        meta = json.loads((src / "provenance.json").read_text())
        assert meta["axis"] == KEY and sha(src / "axis.npz") == meta["axis_file"]
        self.idx = load(src / "axis.npz", "idx")["idx"]
        self.ptr = np.full(SIZE, -1, "i4")
        self.ptr[self.idx] = np.arange(len(self.idx))
        self.arr = {
            name: np.load(src / (name + ".npy"), allow_pickle=False, mmap_mode="r") for name in MODS
        }
        assert all(v.shape == (len(self.idx), SIZE) for v in self.arr.values())

    def bio(self, anchors):
        if not (self.ptr[anchors.indices] >= 0).all():
            raise ValueError("Additional biological source rows must be encoded first")
        anchors.shape[0]
        order = anchors.indptr[:-1]
        src = self.ptr[anchors.indices]
        positions, back = np.unique(src, return_inverse=True)
        bio = {}
        for name, table in self.arr.items():
            values = table[positions].astype("f")
            bio[name] = np.maximum.reduceat(values[back], order, axis=0)
        seq = bio["sequence"]
        esm = bio["esm"]
        fam = bio["family"]
        region = bio["region"]
        pocket = bio["esm_cavity"]
        null = bio["esm_cavity_control"]
        bio["specific_pocket"] = np.maximum(pocket - null, 0)
        ctx = 0.52 * bio["function"] + 0.25 * bio["network"] + 0.23 * bio["pathway"]
        base = 0.31 * seq + 0.22 * esm + 0.27 * fam + 0.11 * region + 0.09 * pocket
        bio["structural"] = base
        bio["context"] = ctx
        bio["fusion"] = 0.79 * base + 0.21 * ctx
        return bio


def signals(h, k, q):
    raw = h.chemical_signals(q)
    co = h.co_signals(q)
    bio = k.bio(h.anchors[q])
    pop = np.broadcast_to(h.pop, (len(q), SIZE))
    primary = raw["active_focused"] * 0.55 + raw["active_mean"] * 0.45
    chem = np.log1p(primary) * (0.3 + 0.7 * raw["rate_focused"]) * (0.3 + 0.7 * raw["best"] ** 2)
    cond = 0.45 * normalize(np.log1p(co["co_contrast"] * 16)) + 0.55 * normalize(
        np.log1p(co["co_raw"] * 16)
    )
    linear = 0.55 * normalize(chem) + 0.37 * cond + 0.08 * normalize(pop)
    link = bio["fusion"] * (0.42 + 0.58 * h.hot**0.5)
    sharp = normalize(link**3)
    hybrid = 0.66 * linear + 0.34 * sharp
    shuffled = bio["fusion"][:, h.scramble] * (0.42 + 0.58 * h.hot**0.5)
    recipes = {
        "pop": pop,
        "chem_nearest": raw["best"],
        "chem_vote": np.log1p(primary),
        "chem_signed": chem,
        "coactive": co["co_raw"],
        "conditional": cond,
        "chem_profile": linear,
        "biology": bio["fusion"],
        "sequence": bio["sequence"],
        "family": bio["family"],
        "esm": bio["esm"],
        "structure": bio["structural"],
        "function": bio["function"],
        "network": bio["network"],
        "pathway": bio["pathway"],
        "pocket": bio["esm_cavity"],
        "pocket_null": bio["esm_cavity_control"],
        "bio_support": link,
        "bio_shuffle": shuffled,
        "joint_evidence": hybrid,
        "joint_shuffle": 0.66 * linear + 0.34 * normalize(shuffled**3),
    }
    return raw, co, bio, recipes
