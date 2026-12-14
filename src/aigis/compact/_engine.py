"""Numerical reference for the compact, four-encoder CPU model.

The release loader verifies the entire data bundle before instantiating the
engine. Keep the ordered feature blocks and float conversions aligned with
the fitted trees. The compact readout is separate from the broad-target API.
"""

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator as fg
from scipy import sparse
from scipy.special import expit

from .._molecule import KEYS, dice_scores, fingerprints

T = 2637


def design(j, sim, mask, k=16):
    """Construct study features from the nearest reference ligands and their publications."""
    # Per-anchor, per-study rows. 1 <= k <= 16, restricted by best chemical neighbour.
    n, m = j.shape
    U = mask.shape[1]
    x = sim.astype("f")
    avg = (x * np.array([0.31, 0.20, 0.16, 0.18, 0.15], "f")).sum(2)
    a = 0.7 * avg + 0.3 * x.max(2)
    ids = j.ravel()
    rep = np.diff(mask.indptr)[ids]
    g = np.repeat(np.arange(len(ids)), rep)
    h = mask.indptr[ids[g]] + np.arange(len(g)) - (rep.cumsum() - rep)[g]
    jj = mask.indices[h]
    idx = g // m
    at = g % m
    seq0 = idx * U + jj
    order = np.lexsort((at, seq0))
    g = g[order]
    pq = seq0[order]
    start = np.r_[0, np.flatnonzero(pq[1:] != pq[:-1]) + 1]
    size = np.diff(np.r_[start, len(g)])
    qid = pq[start] // U
    first = g[start] % m
    p = np.lexsort((pq[start], first, qid))
    qt = qid[p]
    sz = np.bincount(qt, minlength=n)
    assert sz.min() > 0
    rank = np.arange(len(p)) - (sz.cumsum() - sz)[qt]
    pick = rank < k
    p = p[pick]
    iq = qid[p]
    study = pq[start[p]] % U
    fx = first[p]
    gx = size[p]
    x0 = x[iq, fx]
    top = a.max(1)
    s = a[iq, fx]

    def total(t):
        return np.add.reduceat(t.ravel()[g], start)[p]

    def best(t):
        return np.maximum.reduceat(t.reshape(n * m, -1)[g], start, axis=0)[p]

    def nxt(r):
        index = g[start[p] + np.minimum(r - 1, gx - 1)] % m
        return np.column_stack(
            [a[iq, index], a[iq, index] - s, np.log1p(index), index - fx, gx >= r]
        )

    denom = np.diff(mask.indptr)[j].clip(1)
    ranks = np.broadcast_to(np.arange(m), (n, m))
    peak = best(x)
    mean = total(a) / gx
    sd = (total(a * a) / gx - mean**2).clip(0) ** 0.5
    fields = [
        np.column_stack(
            [
                s,
                s - top[iq],
                avg[iq, fx],
                top[iq],
                np.log1p(fx),
                np.log1p(gx),
                rank[pick],
                np.log1p(sz[iq]),
                avg[iq, fx] - avg.max(1)[iq],
                s - mean,
                sd,
                x0.std(1),
                x0.max(1) - s,
                denom[iq, fx],
                total(1.0 / denom) / gx,
            ]
        ),
        x0,
        peak,
        peak - x.max(1)[iq],
        best(x / denom[:, :, None] ** 0.5),
        nxt(2),
        nxt(3),
        nxt(6),
        nxt(12),
    ]
    for temp in (8, 18, 40):
        w = np.exp((a - top[:, None]) * temp)
        fields.append(
            np.column_stack([total(w), total(w / denom), total(w) / w.sum(1)[iq]])
        )
    for t in [3, 8, 20, 50]:
        fields.append(
            np.column_stack(
                [total(ranks < t), s - a[iq, t - 1], a[iq, 0] - a[iq, t - 1]]
            )
        )
    fields.append(
        np.column_stack(
            [
                total(1.0 / (1 + ranks)),
                total(np.exp(-0.11 * ranks)),
                top[iq] - a[iq, -1],
            ]
        )
    )
    val = np.column_stack(fields).astype("f")
    assert np.isfinite(val).all()
    return iq, study, val


def prob(r, expected):
    q = r["q"]
    start = np.r_[0, np.flatnonzero(np.diff(q)) + 1]
    assert len(start) == expected

    def soft(a):
        u = np.exp(a - np.maximum.reduceat(a, start)[q])
        return u / np.add.reduceat(u, start)[q]

    m = 0.25 * r["shallow"] + 0.50 * r["deep"] + 0.25 * r["extra"]
    p = expit(m)
    p0 = np.maximum.reduceat(p, start)
    A = p / np.add.reduceat(p, start)[q].clip(1e-6)
    rank = soft(r["rank"] * 0.78)
    z = 0.65 * A + 0.35 * rank
    return p, p0, z, rank, soft(1.3 * m), soft(0.6 * m)


def share(x):
    return x / max(x.sum(), 1e-60)


def strongest(x, n):
    ix = np.flatnonzero(x > 0.0)
    if len(ix) > n:
        limit = np.partition(x[ix], -n)[-n]
        ix = ix[x[ix] >= limit]
    return ix[np.argsort(-x[ix], kind="stable")[:n]]


class Support:
    """Aggregate per-target evidence for either active or weak measurements."""

    def __init__(self, z, cls):
        self.i = i = z[cls + "_i"]
        self.t = t = z[cls + "_t"]
        self.info = z[cls + "_values"]
        self.col, self.start, self.size = np.unique(
            t, return_index=True, return_counts=True
        )
        self.count = self.dense(self.size)
        self.degree = (z["lig_degree"] if cls == "a" else z["lig_neg_degree"])[i]
        self.breadth = (z["lig_degree"] + z["lig_neg_degree"])[i]
        self.kinetics = self.info[:, 0].astype(float) - 6.0
        self.noise = (self.info[:, 0] - self.info[:, 1]).astype(float)
        self.ki = (self.info[:, 3] > 0).astype(float)
        self.kd = (self.info[:, 4] > 0).astype(float)
        self.fraction = 1.0 / self.degree
        self.strength = expit(1.6 * (self.kinetics - 1))
        self.relative = 10.0 ** (self.info[:, 2].astype(float))
        self.target = self.dense(
            np.add.reduceat(self.kinetics, self.start)
        ) / self.count.clip(1)
        self.specificity = 1 / self.breadth
        self.pop = (1.0 / self.count[self.t].clip(1)) ** 0.35

    def dense(self, x):
        h = np.zeros(T, float)
        h[self.col] = x
        return h

    def sum(self, x):
        return self.dense(np.add.reduceat(x, self.start))

    def peak(self, x):
        return self.dense(np.maximum.reduceat(x, self.start))

    def eval(self, x, y, kind):
        # All affinity evidence is aggregated. Top ligand truncation is used only to infer a study.
        result = {"count": self.count}
        e = self.i
        for name in (
            [
                "joint",
                "blend",
                "r2",
                "feat",
                "path",
                "pairs",
                "torsion",
                "consensus",
                "peak",
            ]
            if kind == "a"
            else ["joint", "blend", "r2", "pairs"]
        ):
            u = x[name][e]
            v = u / max(1.0e-8, y[name])
            w = v**24
            total = self.sum(w)
            m = share(total)
            top = self.peak(u)
            result[name + "_max"] = top
            result[name + "_vote"] = m
            if name in ("joint", "blend"):
                t = v**10
                sub = share(self.sum(t))
                sharp = share(self.sum(w * w))
                log = np.log10(0.000000000001 + total)
                result.update(
                    {
                        name + "_diff": top - top.max(),
                        name + "_sharp": sharp,
                        name + "_soft": sub,
                        name + "_n": total
                        / np.maximum(1e-12, (top / max(1.0e-8, y[name])) ** 24),
                        name + "_log": log,
                        name + "_degree": share(self.sum(w * self.fraction)),
                        name + "_self": share(total / self.count.clip(1) ** 0.5),
                    }
                )
            if name == "joint":
                p = np.maximum(total, 1.0e-16)
                ref = top[self.t]
                result.update(
                    select=share(self.sum(w * self.specificity)),
                    near=self.sum((u >= ref - 0.025).astype(float)),
                    closest=self.sum((u >= y[name] - 0.05).astype(float)),
                    weighted=self.sum(w * u) / p,
                    spread=top - self.sum(w * u) / p,
                    active_drug_count=self.sum(w * np.log1p(self.degree)) / p,
                    panel=self.sum(w * np.log1p(self.breadth)) / p,
                )
                if kind == "a":
                    pot = {
                        "margin": self.sum(w * self.kinetics) / p,
                        "sdev": np.sqrt(
                            (
                                self.sum(w * self.kinetics**2) / p
                                - (self.sum(w * self.kinetics) / p) ** 2
                            ).clip(0)
                        ),
                        "range": self.sum(w * self.noise) / p,
                        "strongest": self.peak(u * (self.kinetics >= 1)),
                        "strong": share(self.sum(w * self.strength)),
                        "srate": self.sum(w * (self.kinetics >= 1)) / p,
                        "rel": self.sum(w * self.relative) / p,
                        "best": share(self.sum(w * self.relative)),
                        "high": share(
                            self.sum(w * np.exp(np.clip(self.kinetics, -2, 3)))
                        ),
                        "ki": share(self.sum(w * self.ki)),
                        "kd": share(self.sum(w * self.kd)),
                        "kif": self.sum(w * self.ki) / p,
                        "kdf": self.sum(w * self.kd) / p,
                        "kpeak": self.peak(u * self.ki),
                        "dpeak": self.peak(u * self.kd),
                        "strong0": self.target,
                        "local": self.sum(w * self.kinetics) / p - self.target,
                    }
                else:
                    pot = {
                        "negative": self.sum(w * self.kinetics) / p,
                        "exact": self.sum(w * self.info[:, 5]) / p,
                        "wmean": self.target,
                    }
                result["mass"] = total
        return result, pot


def study_lookup(a, models, mask, x):
    first = strongest(x["blend"], 160)
    if len(first) < 160:
        first = np.argsort(-x["blend"], kind="stable")[:160]
    if not models:
        # For fully excluded publications, use only a vote among remaining study labels.
        index = mask[first].tocoo()
        scale = np.diff(mask.indptr)[first].clip(1)
        score = np.bincount(
            index.col,
            weights=(x["blend"][first[index.row]] / max(1e-6, x["blend"][first[0]]))
            ** 24
            / scale[index.row],
            minlength=len(a["docs"]),
        )
        docs = strongest(score, 16)
        w = share(score[docs])
        conf = w.max(initial=0.0)
        return docs, w, w, conf
    vec = np.column_stack([x[k][first] for k in KEYS]).astype(np.float16)
    q, s, d = design(first[None, :], vec[None, :, :], mask)
    b = {"q": q, "study": s}
    for n, m in models.items():
        b[n] = m.predict(d, raw_score=True, num_threads=1)
    p, c, w, *_ = prob(b, 1)
    return s, w, p, float(c[0])


def study_summary(a, docs, w, p, conf, active, x):
    off = a["d_offset"]
    k = np.arange(len(w))
    order = np.lexsort((docs, -w))
    first = docs[order[0]]
    ii = np.repeat(k, np.diff(off)[docs])
    lengths = np.diff(off)[docs]
    h = off[docs[ii]] + np.arange(len(ii)) - (lengths.cumsum() - lengths)[ii]
    t = a["d_target"][h]
    y, tests, strong, high, mean, size, width, best, npair = (
        a["d_values"][h].astype(float).T
    )
    rate = (y + 0.07 * tests / size) / (size + 0.2)
    freq = y / size
    obs = tests / size
    cond = y / tests

    def total(d):
        return np.bincount(t, weights=d, minlength=T)

    def peak(d):
        out = np.zeros(T)
        np.maximum.at(out, t, d)
        return out

    out = {}
    for key, y0 in [
        ("freq", freq),
        ("rate", rate),
        ("obs", obs),
        ("active", y > 0),
        ("cond", cond),
        ("evidence", obs**0.5 * cond),
        ("strong", strong / size),
        ("weak", (tests - y) / size),
        ("balance", (y + 0.08 * obs) / (npair + 0.2)),
        ("hq", obs * expit(mean - 6.0)),
        ("pref", 10.0 ** (high - best)),
        ("breadth", np.log1p(width)),
    ]:
        out[key] = total(w[ii] * y0)
        if key in ("freq", "obs", "active", "weak", "pref", "strong", "cond"):
            out["raw_" + key] = total(p[ii] * y0)
            out["first_" + key] = total((ii == order[0]) * y0)
            out["peak_" + key] = peak(w[ii] * y0)
    out["n"] = total(np.ones(len(t)))
    out["density"] = total(w[ii] * np.log1p(y))
    out["nobs"] = total(w[ii] * np.log1p(tests))
    out["confidence"] = np.full(T, conf)
    out["bestprob"] = np.full(T, w.max())
    out["ambiguity"] = np.full(T, -w @ np.log(w.clip(1.0e-12)))
    h = a["link_start"]
    j = a["link_index"][h[first] : h[first + 1]]
    keep = np.ones(len(x["joint"]), bool)
    keep[j] = False
    s = x["joint"][active.i]
    w = (s / max(1e-8, s.max())) ** 24
    keep0 = keep[active.i]
    alt = active.sum(w * keep0)
    source = active.sum(w * ~keep0)
    altmax = active.peak(s * keep0)
    out.update(
        alt=share(alt),
        inside=share(source),
        altmax=altmax,
        gap=active.peak(s) - altmax,
        depend=source / (source + alt).clip(1.0e-12),
        change=share(alt) - share(alt + source),
        confidence_change=conf * (share(alt) - share(alt + source)),
    )
    return out, int(first)


def contest(stats, fields):
    out = {}
    for name in fields:
        x = stats[name]
        take = strongest(x, 128)
        r = np.zeros(T, float)
        r[take] = 1.0 / (1.0 + np.arange(len(take)))
        rival = np.full(T, x.max())
        if len(take) > 0:
            rival[take[0]] = x[take[1]] if len(take) > 1 else 0.0
        out[name + "_rr"] = r
        out[name + "_delta"] = x - rival
        out[name + "_ratio"] = x / rival.clip(1e-9)
    return out


class Affinity:
    """Affinity library, five fingerprints and study-level features."""

    def __init__(self, root):
        self.root = root = Path(root)
        with np.load(root / "ligands.npz", allow_pickle=False) as ligand_file:
            ref = dict(ligand_file)
        with np.load(root / "attributes.npz", allow_pickle=False) as detail_file:
            self.a = a = dict(detail_file)
        self.sizes = ref["sizes"]
        self.symbol = ref["symbol"]
        self.accession = ref["accession"]
        self.global_index = ref["global_index"]
        self.view = str(ref["view"])
        self.policy = str(ref["policy"])
        self.fps = [
            [DataStructs.CreateFromBinaryText(s.tobytes()) for s in ref[k]]
            for k in KEYS
        ]
        self.mask = sparse.csr_matrix(
            (np.ones(len(a["doc_index"]), bool), a["doc_index"], a["doc_start"]),
            shape=(self.sizes.shape[1], len(a["docs"])),
        )
        self.labs = Support(a, "a")
        self.weak = Support(a, "w")
        self.models = (
            {
                n: lgb.Booster(model_file=str(root / (n + ".txt")))
                for n in ["shallow", "deep", "rank", "extra"]
            }
            if self.policy == "permitted"
            else {}
        )

    def dice_scores(self, smiles):
        return dice_scores(fingerprints(smiles), self.fps)

    def features(self, vals):
        x = dict(zip(KEYS, vals))
        x["joint"] = (vals[0] + vals[1] + vals[3] + vals[2]) * 0.25
        avg = sum(z * w for z, w in zip(vals, [0.31, 0.20, 0.16, 0.18, 0.15]))
        x["peak"] = vals.max(0)
        x["blend"] = 0.7 * avg + 0.3 * x["peak"]
        x["consensus"] = np.maximum(0, avg - 0.55 * vals.std(0))
        if x["peak"].max() <= 0.0:
            raise ValueError("No shared fingerprint features")
        y = {k: float(s[self.labs.i].max()) for k, s in x.items()}
        docs, w, p, conf = study_lookup(self.a, self.models, self.mask, x)
        x = {k: val.astype(float) for k, val in x.items()}
        a, h = self.labs.eval(x, y, "a")
        b, z = self.weak.eval(
            x, {k: max(y[k], float(g.max()) * 0.25) for k, g in x.items()}, "w"
        )
        b["mass"] *= (
            (max(1e-8, y["joint"], 0.25 * x["joint"].max())) / max(1e-8, y["joint"])
        ) ** 24
        d, first = study_summary(self.a, docs, w, p, conf, self.labs, x)
        hits = np.zeros(T, np.int32)

        def include(scores, k, flag):
            ix = strongest(scores, k)
            hits[ix] |= flag

        include(a["joint_vote"], 38, 1)
        include(a["blend_vote"], 22, 2)
        include(a["joint_max"], 16, 4)
        for key in KEYS + ["consensus", "peak"]:
            include(a[key + "_vote"], 8, 8)
        include(h["strong"], 10, 16)
        include(h["best"], 10, 16)
        include(d["freq"], 12, 32)
        include(d["obs"], 8, 32)
        include(d["alt"], 8, 64)
        include(b["joint_vote"], 7, 128)
        t = np.flatnonzero(hits)
        a.update(
            contest(
                a,
                [
                    "joint_vote",
                    "joint_max",
                    "blend_vote",
                    "joint_soft",
                    "joint_degree",
                    "consensus_vote",
                    "r2_vote",
                ],
            )
        )
        b.update(contest(b, ["joint_vote", "joint_max"]))
        d.update(contest(d, ["rate", "obs", "alt"]))
        diff = {}
        for k in ["joint", "blend", "r2", "pairs"]:
            n = k + "_max"
            vote = k + "_vote"
            r, s = a[vote], b[vote]
            diff[k + "_gap"] = a[n] - b[n]
            diff[k + "_delta"] = r - s
            diff[k + "_cond"] = r / (r + s + 1.0e-9)
            diff[k + "_tally"] = r + s
            diff[k + "_gaplose"] = a[n] - b[n].max()
        u = a.pop("mass")
        v = b.pop("mass")
        n = a["count"]
        m = b["count"]
        diff.update(
            fraction=u / (u + v + 1.0e-10),
            marginal=n / (n + m + 1.0e-7),
            rate=(u + 0.01) / (u + v + 0.02),
            measured=share(u + v),
            negative=share(v),
            net=(u - v) / max(1.0e-16, (u + v).sum()),
            lift=np.log1p(100 * u) - np.log1p(100 * v),
            specific=a["joint_degree"] - b["joint_degree"],
            local_margin=h["margin"] - z["negative"],
            observations=n + m,
        )
        d.update(
            dominance=d["rate"] - a["joint_vote"],
            excess=d["obs"] - diff["measured"],
            adjacent=d["rate"] + a["joint_vote"],
            mixing=d["rate"] * a["blend_vote"],
            explanation=d["confidence"] * (d["freq"] - a["joint_vote"]),
            waning=d["freq"] - d["weak"],
        )
        # Panel size and selectivity use measured weak labels, so keep them out of the positive-only ablation.
        for k in ["select", "panel"]:
            diff["positive_" + k] = a.pop(k)
        features = {"A": a, "H": h, "W": {**b, **z}, "C": diff, "D": d}
        label = []
        mat = []
        for letter, fields in features.items():
            for name, g in fields.items():
                label.append(letter + "_" + name)
                mat.append(g[t])
        val = np.column_stack(mat).astype("f")
        assert np.isfinite(val).all()
        return (
            t,
            hits[t],
            val,
            label,
            {
                "study": int(self.a["docs"][first]),
                "study_confidence": float(conf),
                "max_r2": float(vals[0].max()),
                "max_joint": y["joint"],
                "max_affinity_share": float(a["joint_vote"].max()),
                # Preserve support for neural additions too, without changing their trained features.
                "best_positive": a["joint_max"],
                "best_weak": b["joint_max"],
            },
        )


def make_fingerprints(smiles):
    mols = [Chem.MolFromSmiles(s) for s in smiles]
    if any(m is None or not m.GetNumAtoms() for m in mols):
        raise ValueError("Invalid or empty SMILES")
    gen = {
        "r2": fg.GetMorganGenerator(radius=2, fpSize=2048),
        "r3": fg.GetMorganGenerator(radius=3, fpSize=2048),
        "feat": fg.GetMorganGenerator(
            radius=2,
            fpSize=2048,
            atomInvariantsGenerator=fg.GetMorganFeatureAtomInvGen(),
        ),
        "pairs": fg.GetAtomPairGenerator(fpSize=2048, includeChirality=True),
        "path": fg.GetRDKitFPGenerator(maxPath=6, fpSize=2048),
        "torsion": fg.GetTopologicalTorsionGenerator(
            fpSize=2048, includeChirality=True
        ),
        "chiral": fg.GetMorganGenerator(
            radius=2, fpSize=4096, includeChirality=True, countSimulation=True
        ),
    }
    out = {}
    for n, f in gen.items():
        a = f.GetFingerprints(mols, numThreads=1)
        bits = np.frombuffer(
            b"".join(DataStructs.BitVectToBinaryText(x) for x in a), dtype=np.uint8
        )
        out[n] = np.unpackbits(
            bits.reshape(len(mols), -1), axis=1, bitorder="little"
        ).astype("f")
    return out


def activation(x):
    return x / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def run8(f, fp):
    """Evaluate the quantised encoder with separate activity, observation and conditional heads."""
    z = f
    x = np.column_stack([fp[s] for s in z["features"]]).astype("f", copy=False)

    def mat(y, k):
        w = z[k]
        scale = z[k + "_mult"]
        if k == "first" and len(y) < 4:
            assert np.all((y == 0.0) | (y == 1.0))
            return (
                np.array(
                    [w[:, np.flatnonzero(row)].sum(1, dtype=np.int32) for row in y],
                    dtype="f",
                )
                * scale
            )
        return (y @ w.T.astype("f")) * scale

    for layer in ["first", "second"]:
        x = activation(
            (mat(x, layer) - z[layer + "mean"]) * z[layer + "scale"] + z[layer + "bias"]
        )
    return np.array(
        [mat(x, k) + z[k + "bias"] for k in ("act", "obs", "cond")], dtype="f"
    )


def joint(a):
    return 0.6 * a[0] + 0.4 * (a[1] - np.logaddexp(0.0, -a[2]))


def mapped_grid(heads, axis, m, base, span=30):
    """Take the union of affinity candidates and neural proposals on the common protein index."""
    # heads is a dictionary of output triplets. axis is in the order used by the neural bank.
    avg = np.mean([h for h in heads.values()], axis=0)
    z = joint(avg)
    orig_q, orig_t, orig_x, orig_names = base
    B = z.shape[0]
    ok = np.zeros((B, m), bool)
    ok[orig_q, orig_t] = True
    new = np.argpartition(-z, span - 1, axis=1)[:, :span]
    ok[np.arange(B)[:, None], axis[new]] = True
    q, t = np.nonzero(ok)
    loc = np.full(m, -1, "i4")
    loc[axis] = np.arange(len(axis))
    ix = loc[t]
    valid = ix >= 0
    ij = np.searchsorted(q * m + t, orig_q * m + orig_t)
    assert np.all((q[ij] == orig_q) & (t[ij] == orig_t))
    added = np.ones(len(t), bool)
    added[ij] = False
    x0 = np.zeros((len(t), len(orig_names)), "f")
    x0[ij] = orig_x
    fx = {}

    def evidence(u):
        return np.where(valid, u[q, ix], 0.0).astype("f")

    def summary(key, a):
        v = evidence(a)
        fx[key] = v
        fx[key + "_gap"] = v - a.max(1)[q]
        fx[key + "_z"] = (v - a.mean(1)[q]) / a.std(1)[q].clip(0.01)
        j = np.argsort(-a, axis=1, kind="stable")
        rank = np.empty_like(j, dtype="i4")
        rank[np.arange(B)[:, None], j] = np.arange(a.shape[1])
        fx[key + "_rr"] = 1.0 / (1.0 + np.where(valid, rank[q, ix], 1.0e5))
        for temp in (1.0, 2.0):
            exp = np.exp((a - a.max(1, keepdims=True)) / temp)
            w = exp / exp.sum(1, keepdims=True)
            fx[key + ("_prob" if temp == 1 else "_soft")] = evidence(w)
            if temp == 1:
                fx[key + "_concentration"] = w.max(1)[q]
                fx[key + "_entropy"] = -(np.log(w.clip(1.0e-9)) * w).sum(1)[q]
                top = np.partition(a, -2, axis=1)[:, -2:]
                other = np.where(rank[q, ix] == 0, top[q, 0], top[q, 1])
                fx[key + "_margin"] = v - other

    a, o, c = avg
    v = o - np.logaddexp(0.0, -c)
    for key, value in [
        ("score", z),
        ("active", a),
        ("observed", o),
        ("strength", c),
        ("product", v),
        ("difference", a - o),
    ]:
        summary("V_" + key, value)
    fx["V_present"] = valid
    fx["V_added"] = added
    base_act = fx["V_score_prob"]
    joint_values = []
    ranks = []
    strength = []
    for j, (key, arr) in enumerate(heads.items()):
        y = joint(arr)
        pos = np.where(valid, y[q, ix], -np.inf)
        best = y.max(1, keepdims=True)
        delta = np.where(valid, pos - best[:, 0][q], -40.0)
        prob = np.exp(delta) / np.exp(y - best).sum(1)[q]
        joint_values.append(np.where(valid, pos, -20.0))
        ranks.append(prob)
        strength.append(evidence(arr[2]))
        for suf, h in [
            ("m", evidence(arr[0])),
            ("o", evidence(arr[1])),
            ("c", strength[-1]),
            ("b", delta),
            ("p", prob),
            ("gap", prob - base_act),
        ]:
            fx["U_" + str(j) + "_" + suf] = h
    for g, h in [("value", joint_values), ("probs", ranks), ("strength", strength)]:
        v0 = np.array(h)
        for i, a1 in [
            ("min", v0.min(0)),
            ("max", v0.max(0)),
            ("sd", v0.std(0)),
            ("avg", v0.mean(0)),
        ]:
            fx["V_" + g + "_" + i] = a1
    fx["V_votes"] = np.sum(np.array(ranks) > 0.50, 0)
    fx["V_low"] = np.sum(np.array(ranks) < 0.01, 0)
    for key in [
        "A_joint_vote",
        "A_blend_vote",
        "H_strong",
        "C_measured",
        "D_rate",
        "D_alt",
        "D_obs",
        "A_consensus_vote",
    ]:
        val = x0[:, orig_names.index(key)]
        prefix = "F_" + key
        fx[prefix + "_diff"] = base_act - val
        fx[prefix + "_sum"] = base_act + val
        fx[prefix + "_log"] = fx["V_score_gap"] - np.log(val.clip(1e-9))
        fx[prefix + "_product"] = base_act * val
    for k in ["D_cond", "C_fraction", "C_marginal", "C_rate"]:
        fx["F_" + k] = expit(fx["V_strength"]) - x0[:, orig_names.index(k)]
    val = np.column_stack([x0, *fx.values()]).astype("f", copy=False)
    labels = list(orig_names) + list(fx)
    assert np.isfinite(val).all() and len(labels) == len(set(labels))
    return q, t, val, labels, added


def normalize(scores):
    a = np.column_stack(scores).astype(float)
    return ((a - a.mean(0)) / a.std(0).clip(0.001)).mean(1)


class Engine:
    """Load a verified local resource directory and score one molecule at a time."""

    def __init__(self, folder):
        root = Path(folder)
        self.settings = json.loads((root / "settings.json").read_text(encoding="utf-8"))
        self.db = Affinity(root)
        with np.load(root / "index.npz", allow_pickle=False) as mapping:
            self.axis = mapping["axis"]
        self.cols = self.settings["features"]
        self.nets = {}
        self.links = self.settings["banks"]
        self.recipes = self.settings["recipes"]
        for n in {x for v in self.links.values() for x in v}:
            with np.load(root / (n + ".npz"), allow_pickle=False) as encoded:
                self.nets[n] = dict(encoded)
        self.feat_index = {f: i for i, f in enumerate(self.cols)}
        self.models = [
            [lgb.Booster(model_file=str(root / f"{k}_{i}.txt")) for k in self.recipes]
            for i in range(3)
        ]

    def features(self, s):
        t, _, val, names, audit = self.db.features(self.db.dice_scores(s))
        fp = make_fingerprints([s])
        values = {}
        for name, members in self.links.items():
            parts = [run8(self.nets[n], fp) for n in members]
            h = np.zeros_like(parts[0])
            for piece in parts:
                h += piece / len(parts)
            values[name] = h
        _q, t, X, keys, added = mapped_grid(
            values, self.axis, T, (np.zeros(len(t), "i4"), t, val, names)
        )
        if keys != self.cols:
            raise RuntimeError("Scorer and model use different evidence columns")
        return t, X, added, audit

    def predict(self, smiles, top=10, group=None, return_data=False):
        if top < 1:
            raise ValueError("Please use a positive target count")
        if not smiles or not smiles.strip():
            raise ValueError("Supply a nonempty SMILES string")
        t, X, add, notes = self.features(smiles)
        voters = []
        for i in [group] if group is not None else range(3):
            raw = []
            for model in self.models[i]:
                field = [self.feat_index[n] for n in model.feature_name()]
                raw.append(model.predict(X[:, field], raw_score=True, num_threads=1))
            voters.append(normalize(raw))
        score = np.mean(voters, axis=0)
        if not np.isfinite(score).all():
            raise ValueError("Nonfinite ranker output")
        b = self.db
        order = np.lexsort((b.global_index[t], -score))[:top]
        if return_data:
            return t, X, score, t[order], notes
        result = {
            "model": self.settings["model"],
            "reference_view": b.view,
            "candidate_count": len(t),
            "disconnected_input": "." in smiles,
            "same_morgan2_as_reference": notes["max_r2"] >= 1.0,
            "closest_joint_similarity": round(notes["max_joint"], 5),
            "study_estimate": int(notes["study"]),
            "study_score": round(notes["study_confidence"], 5),
            "output": "Relative ranking of recorded human targets. Scores are not binding probabilities.",
            "targets": [
                {
                    "rank": j + 1,
                    "symbol": str(b.symbol[t[r]]),
                    "accession": str(b.accession[t[r]]),
                    "score": round(float(score[r]), 6),
                    "neural_addition": bool(add[r]),
                    "affinity_positive_count": int(b.labs.count[t[r]]),
                    "affinity_weak_count": int(b.weak.count[t[r]]),
                    "affinity_positive_similarity": (
                        round(float(notes["best_positive"][t[r]]), 6)
                        if b.labs.count[t[r]]
                        else None
                    ),
                    "affinity_weak_similarity": (
                        round(float(notes["best_weak"][t[r]]), 6)
                        if b.weak.count[t[r]]
                        else None
                    ),
                    "affinity_evidence": round(
                        float(X[r, self.cols.index("A_joint_vote")]), 6
                    ),
                    "alternative_study_evidence": round(
                        float(X[r, self.cols.index("D_alt")]), 6
                    ),
                }
                for j, r in enumerate(order)
            ],
        }
        return result
