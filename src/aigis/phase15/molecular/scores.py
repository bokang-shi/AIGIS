"""Frozen head lookup and features consumed by the proposal, routing and ranking models."""

import hashlib
import json

import numpy as np
from scipy.special import log_expit

from .assets import TARGETS, Assets, read


class Molecular:
    names = [
        "molecular",
        "broad",
        "affinity",
        "inhibition",
        "obs_aff",
        "obs_inh",
        "resp_aff",
        "resp_inh",
        "weak_aff",
        "weak_inh",
    ]

    def __init__(self, root, group="23", model="fusion01", *, device="cpu"):
        self.device = device
        if group not in ("23", "public_dev", "blind") or model != "fusion01":
            raise ValueError("Unrecognised molecular replay group or model")
        self.assets = Assets(root)
        self.early = group == "public_dev"
        self.root = self.assets.mol / model / group
        with np.load(self.root / "index.npz") as f:
            self.top = f["top"]
            self.novel = f["novel"]
            self.norm = f["norm"]
            self.original = f["original"]
            self.j = f["offset"].astype("i8")
        self.h = np.load(self.root / "hidden.npy", mmap_mode="r")
        with np.load(self.root.parent / "readout.npz") as f:
            self.w = f["W"]
            self.b = f["b"]
            self.ct = f["count"]
        self.d, self.n = self.h.shape[-1], len(self.h)
        assert self.n == len(self.norm) and self.w.shape == (7, 2637, self.d)

    def score(self, q, t):
        a, b = np.broadcast_arrays(np.asarray(q), np.asarray(t))
        if a.dtype.kind not in "iu" or b.dtype.kind not in "iu":
            raise TypeError("integer indices required")
        i = a.ravel()
        j = b.ravel()
        if len(i) and (
            i.min() < 0 or i.max() >= self.n or j.min() < 0 or j.max() >= 2637
        ):
            raise IndexError()
        out = np.empty((len(i), 10), "f")
        for at in range(0, len(i), 8192):
            sl = slice(at, at + 8192)
            ii = i[sl]
            jj = j[sl]
            u = self.h[ii]
            scale = self.norm[ii]
            y = self.b[:, jj].T.copy()
            for k in range(7):
                h = u[:, 0 if k < 6 else -1]
                y[:, k] += np.einsum("ij,ij->i", h, self.w[k, jj], dtype="f")
            cnt = self.ct[:, :, jj]
            no = cnt[:2].sum(1).T == 0
            ex = y[:, :2]
            ex[cnt[:2, 0].T == 0] = -100.0
            obs = y[:, 2:4]
            obs[no] = -100.0
            resp = y[:, 4:6]
            resp[no] = 0.0
            broad = y[:, 6]
            broad[cnt[2].sum(0) == 0] = -100.0
            pb = np.exp(broad - scale[:, 0])
            p = np.exp(
                0.6 * ex + 0.4 * (obs - np.logaddexp(0.0, -resp)) - scale[:, 1:3]
            )
            po = np.exp(obs - scale[:, 3:5])
            weak = po * np.exp(-np.logaddexp(0.0, resp))
            row = out[sl]
            row[:, 0] = (pb + p.sum(1)) / 3.0
            row[:, 1] = pb
            row[:, 2:4] = p
            row[:, 4:6] = po
            row[:, 6:8] = resp
            row[:, 8:] = weak
        return out.reshape((*a.shape, 10))

    def spread(self, q, t):
        """Masked-input uncertainty is evaluated on Broad/General first 30 plus the neural top 8 new candidates. Other cells return NaN."""
        if not hasattr(self, "table"):
            broad, general = self.assets.parents(self.root.name)
            self.table = np.c_[broad, general, self.novel]
            self.s = np.load(self.root / "spread.npy", mmap_mode="r")
        a, b = np.broadcast_arrays(np.asarray(q), np.asarray(t))
        i = a.ravel()
        j = b.ravel()
        result = np.full(len(i), np.nan, "f")
        for at in range(0, len(i), 32768):
            sl = slice(at, at + 32768)
            cols = self.table[i[sl]]
            hit = cols == j[sl, None]
            ok = hit.any(1)
            result[sl][ok] = self.s[i[sl][ok], hit.argmax(1)[ok]]
        return result.reshape(a.shape)

    def joint(self, q, t, *, adapt="coupled"):
        """Retrieve aligned joint and adapter output at precomputed development coordinates."""
        if self.root.name == "blind":
            from .engine import MolecularEngine

            if not hasattr(self, "_engine"):
                self._engine = MolecularEngine(self.assets.root, self.device)
            return self._engine.blind_joint(q, t, self.original, adapt=adapt)
        era = "early" if self.early else "all"
        if adapt not in ("coupled", True, False, None):
            raise ValueError("Only coupled and hard adapter checkpoints are used")
        anchor = read(self.assets.fusion / "combined_anchor.npz", "q", "t")
        selected = anchor["q"] >= 18324 if self.early else anchor["q"] < 18324
        idx = _locations(
            anchor["q"][selected] - (18324 if self.early else 0),
            anchor["t"][selected],
            q,
            t,
        )

        def columns(path):
            z = read(path, "names", "score")
            if len(z["score"]) != int(selected.sum()):
                raise ValueError(
                    "Adapter outputs and development candidate rows are misaligned"
                )
            return dict(zip(z["names"].tolist(), z["score"][idx].T, strict=True))

        raw = columns(self.assets.joint(era).with_name("pred1.npz"))
        if not adapt:
            return raw, None, None
        return raw, *(
            columns(self.assets.adapter(era, tag).with_name("prediction.npz"))
            for tag in ("coupled", "hard")
        )

    def evidence(self, q, t):
        if self.root.name == "blind":
            return self._blind_evidence(q, t)
        folder = self.assets.mol / "dense"
        meta = read(folder / "dev_graph.npz", "q", "t", "x", "count")
        extra = read(self.assets.fusion / "dev_extra.npz", "q", "t")
        idx = _locations(
            np.r_[meta["q"], extra["q"]],
            np.r_[meta["t"], extra["t"]],
            np.asarray(q, dtype=np.int64) + (18324 if self.early else 0),
            t,
        )
        wide = read(folder / "dev_w_graph.npz", "x", "count")

        def gather(data, file):
            base = idx < len(data)
            out = np.empty((len(idx), *data.shape[1:]), dtype=data.dtype)
            out[base] = data[idx[base]]
            if not base.all():
                out[~base] = np.load(folder / file, mmap_mode="r", allow_pickle=False)[
                    idx[~base] - len(data)
                ]
            return out

        return (
            gather(meta["x"], "dev_extra_graph.npy"),
            meta["count"],
            gather(wide["x"], "dev_extra_w_graph.npy"),
            wide["count"][int(self.early)],
        )

    def _blind_evidence(self, q, t):
        """Read only label-free proposals, molecular fields and the associated digests."""
        if not hasattr(self, "_tables"):
            keys = read(self.assets.fusion / "blind_coords.npz", "q", "t")
            folder = self.assets.mol / "dense"
            tables = []
            hashes = {
                k: hashlib.sha256(np.ascontiguousarray(v)).hexdigest()
                for k, v in keys.items()
            }
            for name in ["blind_graph", "blind_w_graph"]:
                state = json.loads((folder / (name + ".json")).read_text())
                if state["hashes"] != hashes or int(state["rows"]) != len(keys["q"]):
                    raise ValueError(
                        "Cached molecular features have a different coordinate order"
                    )
                plane = np.load(
                    folder / (name + ".npy"), mmap_mode="r", allow_pickle=False
                )
                if len(plane) != len(keys["q"]):
                    raise ValueError("Incomplete molecular cache")
                tables.extend([plane, np.asarray(state["count"], dtype="i4")])
            self._tables = (keys, tables)
        keys, tables = self._tables
        q, t = np.broadcast_arrays(np.asarray(q), np.asarray(t))
        if (
            q.ndim != 1
            or not len(q)
            or q.dtype.kind not in "iu"
            or t.dtype.kind not in "iu"
        ):
            raise ValueError("Provide nonempty one-dimensional query and target IDs")
        begin, end = np.searchsorted(keys["q"], [int(q.min()), int(q.max()) + 1])
        sl = slice(begin, end)
        if begin == end:
            raise KeyError("No matching blind proposals")
        if not np.array_equal(keys["q"][sl], q) or not np.array_equal(keys["t"][sl], t):
            sl = _locations(keys["q"][sl], keys["t"][sl], q, t) + begin
        return tables[0][sl], tables[1], tables[2][sl], tables[3]


def _locations(src_q, src_t, q, t):
    """Reject a cache miss rather than substituting another proposal's score."""
    q, t = np.broadcast_arrays(np.asarray(q), np.asarray(t))
    if q.ndim != 1 or np.any((t < 0) | (t >= TARGETS)) or np.any(q < 0):
        raise IndexError("Expected vectors of valid (query, target) coordinates")
    keys = src_q.astype(np.int64) * TARGETS + src_t
    order = np.argsort(keys, kind="stable")
    want = q.astype(np.int64) * TARGETS + t
    hit = order[np.searchsorted(keys[order], want).clip(max=len(keys) - 1)]
    if not np.array_equal(keys[hit], want):
        raise KeyError(
            "Prediction coordinates not in this cache. Use molecular inference."
        )
    return hit


def molecular(m, q, t):
    r = m.score(q, t)
    top = m.top[q]
    # This implementation uses the rank as a covariate only, and admits candidates absent from the neural top 64.
    hit = top == t[:, None]
    rank = np.where(hit.any(1), hit.argmax(1) + 1, 96)
    return r, rank


def mcolumns(a, rank, off, q):
    p = a[:, :6].clip(1e-15)
    rep = {k: np.log(p[:, j]) for j, k in enumerate(Molecular.names[:6])}
    rep.update(resp_aff=a[:, 6], resp_inh=a[:, 7], m_rank=np.asarray(rank, "f"))
    for k in [8, 9]:
        rep[Molecular.names[k]] = np.log(a[:, k].clip(1e-15))
    rep["interest"] = np.log(p[:, 4:].sum(1))
    rep["condition"] = (
        np.log((p[:, 4:] - a[:, 8:]).sum(1).clip(1.0e-15)) - rep["interest"]
    )
    rep["favoured"] = np.sum(a[:, 6:8] * p[:, 2:4], axis=1) / p[:, 2:4].sum(1)
    rep["respond"] = log_expit(rep["favoured"])
    rep["joint"] = np.log(np.mean(p[:, 2:4], axis=1))
    rep["m_difference"] = rep["joint"] - rep["broad"]
    rep["m_margin"] = rep["joint"] - np.log(a[:, 8:10].mean(1).clip(1e-15))
    for k in ("molecular", "broad", "joint", "interest", "respond"):
        peak = np.maximum.reduceat(rep[k], off)[q]
        rep["m_gap_" + k] = rep[k] - peak
    return rep


def dense(u, t, count):
    # Across affinity and inhibition, retain conditional support as well as active ligand mass.
    a = {}
    for j, k in enumerate(["A", "Aw", "I", "Iw"]):
        for h, key in enumerate(["peak", "m16", "m32"]):
            a["d" + k + key] = u[:, j, h]
    for j, k in enumerate(["A", "Aw", "I", "Iw"]):
        a["count" + k] = np.log1p(count[j, t]).astype("f")
    sa = (count[0] + count[2])[t].astype("f")
    sw = (count[1] + count[3])[t].astype("f")
    joint = (sa > 0) & (sw > 0)
    for h, k in [(1, "16"), (2, "32")]:
        scale = float(k)
        active = np.logaddexp(u[:, 0, h], u[:, 2, h])
        weak = np.logaddexp(u[:, 1, h], u[:, 3, h])
        f = np.log1p(sa + sw) - 0.88 * scale - 1.0
        act = np.logaddexp(active, f)
        neg = np.logaddexp(weak, f)
        a["mass" + k] = act - 0.48 * np.log1p(sa)
        a["weak" + k] = neg - 0.48 * np.log1p(sw)
        a["conditional" + k] = np.where(joint, act - neg, 0.0)
        z = np.where(joint, act - neg - 0.42 * (np.log1p(sa) - np.log1p(sw)), 0.0)
        a["evidence" + k] = log_expit(z)
        a["both" + k] = a["mass" + k] + 1.3 * a["evidence" + k]
    ap = np.maximum(u[:, 0, 0], u[:, 2, 0])
    wp = np.maximum(u[:, 1, 0], u[:, 3, 0])
    a["peak"] = ap
    a["wpeak"] = wp
    a["d_response"] = log_expit(24.0 * np.where(joint, ap - wp, 0.0))
    a["d_vote"] = np.where(joint, ap - wp, 0.0)
    return {"ligand_" + k: v.astype("f", copy=False) for k, v in a.items()}


def wg(x, count, t):
    d = {}
    for j, label in enumerate(["A", "W"]):
        for i, u in enumerate(["peak", "m16", "m32"]):
            d[label + u] = x[:, j, i]
        d[label + "size"] = np.log1p(count[j, t]).astype("f")
    a, w = count[:, t].astype("f")
    ok = (a > 0) & (w > 0)
    for i, s in enumerate([16, 32], 1):
        f = np.log1p(a + w) - s * 0.88 - 1
        p = np.logaddexp(x[:, 0, i], f)
        r = np.logaddexp(x[:, 1, i], f)
        d["agg" + str(s)] = p - 0.48 * np.log1p(a)
        d["weak" + str(s)] = r - 0.48 * np.log1p(w)
        d["pref" + str(s)] = np.where(
            ok, p - r - 0.42 * (np.log1p(a) - np.log1p(w)), 0.0
        )
    d["diff"] = np.where(ok, x[:, 0, 0] - x[:, 1, 0], 0.0)
    d["delta"] = d["agg32"] - d["agg16"]
    d["ratio"] = d["delta"] - d["weak32"] + d["weak16"]
    return {"wideg_" + k: v for k, v in d.items()}
