"""Fit the original 36-parameter General policy against three prepared development inputs.

The 96 nominees per query are fixed before the assay rows are inspected. The signed
comparison rows enter the objective only and are scored separately from the nominee list.
"""

import ctypes as ct
import gc
import time

import numpy as np
import pandas as pd
from scipy.stats import qmc

from ..molecular.assets import read
from .data import partitions

N = 96
COMP = [
    "molecular",
    "paper",
    "price",
    "observed",
    "conditional",
    "within",
    "within_bio",
    "broad",
    "weak",
    "positive",
    "local",
    "evidence",
    "count",
    "five",
    "balanced",
    "ppb",
]


def grouped(i, v, m):
    return np.bincount(i, weights=v, minlength=m)


class Units:
    def __init__(self, k, s, lane, d):
        self.s = s
        self.l = lane
        self.kind = k
        self.idx = d.index.to_numpy()
        self.q = d.q.to_numpy()
        self.y = d.y.to_numpy().astype(bool)
        self.t = d.t.to_numpy()
        self.e = d.e.to_numpy()
        panel, self.i, self.inv = np.unique(
            d.panel, return_index=True, return_inverse=True
        )
        self.panel = panel
        n = self.n = len(panel)
        ix = self.i
        a = self.a = grouped(self.inv, self.y, n)
        w = grouped(self.inv, ~self.y, n)
        self.positive = a > 0
        self.mix = (a * w) > 0
        self.sample = d.sampled.values[ix] if "sampled" in d else np.ones(n, bool)
        if "mixed" in d:
            np.testing.assert_array_equal(self.mix, d.mixed.values[ix])
        assert (
            np.all(self.q == self.q[ix][self.inv])
            and not d.duplicated(["panel", "t"]).any()
        )
        if k not in ("screens", "dm"):
            self.uid, self.u = np.unique(d.doc.values[ix], return_inverse=True)
            self.cluster = self.uid
        else:
            self.uid = panel
            self.u = np.arange(n)
            self.cluster = d.group.values[ix]
        self.nu = len(self.uid)
        # The assignment of probe rows never changes a candidate set or a query descriptor.
        r = pd.DataFrame({"grp": self.inv, "r": np.arange(len(d))})
        m = r[self.y].merge(r[~self.y], on="grp", suffixes=["a", "w"])
        self.ai = m.ra.to_numpy()
        self.wi = m.rw.to_numpy()
        self.mixid = m.grp.to_numpy()
        self.nt = np.bincount(self.mixid, minlength=n)
        self.qid = self.q[ix]


def panelwt(u, sel):
    # Identical document and molecule weights to measure13.Units.
    size = np.bincount(u.u[sel], minlength=u.nu)
    return sel / np.maximum(size[u.u], 1) / max(1, np.sum(size > 0))


def prep(bank, k, ds):
    g = read(bank.input_port / f"select/{k}_{ds}.npz")
    records = bank.data(ds)
    n = len(g["x"])
    ids = g["ids"]
    np.testing.assert_array_equal(g["q"], records.q.values)
    np.testing.assert_array_equal(g["t"], records.t.values)
    catalogue = pd.read_table(bank.catalogue, na_filter=False)
    if not np.array_equal(catalogue.t, np.arange(len(catalogue))):
        raise ValueError("Unaligned protein axis")
    arms = []
    weights = []
    classes = []
    ix = []
    delta = []
    w_pair = []
    c_pair = []
    qid = []
    key = []
    # Stable identifier tie break
    order = np.argsort(catalogue.global_id.to_numpy()[ids], axis=1)
    sorted0 = np.take_along_axis(ids, order, 1)
    xx = np.take_along_axis(g["x"], order[..., None], axis=1)
    for source, lane, frame in partitions(ds, records):
        u = Units(ds, source, lane, frame)
        h = sorted0[u.q] == u.t[:, None]
        ii = np.flatnonzero(h.any(1))
        zz = np.zeros((u.n, N), "i1")
        zz[u.inv[ii], np.argmax(h[ii], axis=1)] = 2 * u.y[ii].astype("i1") - 1
        w = panelwt(u, u.sample & u.positive)
        weights.append(np.stack([w / u.a.clip(1), w, panelwt(u, u.sample)], -1))
        classes.append(np.full(u.n, len(key)))
        ix.append(u.qid)
        arms.append(zz)
        delta.append(g["p"][u.idx[u.ai]] - g["p"][u.idx[u.wi]])
        w_pair.append((panelwt(u, u.mix) / u.nt.clip(1))[u.mixid])
        c_pair.append(np.full(len(u.ai), len(key)))
        qid.append(u.qid[u.mixid])
        key.append(u.s + "_" + u.l)
    cat = np.concatenate

    def ordered(i, *lst):
        x = cat(i)
        idx = np.argsort(x)
        return [np.r_[0, np.cumsum(np.bincount(x, minlength=n))]] + [
            cat(z)[idx] for z in lst
        ]

    part = ordered(ix, classes, weights, arms)
    p0 = ordered(qid, c_pair, w_pair, delta)
    a = [
        np.ascontiguousarray(v, dtype=ty)
        for v, ty in zip(
            [g["c"], xx, *part, *p0],
            ["f", "f", "i4", "i4", "f", "i1", "i4", "i4", "f", "f"],
        )
    ]
    return key, a


def engine(data, w, threads=2):
    """Call the compiled development kernel after checking every packed dimension."""
    from .._stack._location import NATIVE

    key, a = data
    p = np.array(w, order="C", dtype="f")
    n = len(a[0])
    groups = len(key)
    q = np.zeros((len(w), groups, 5), "d")
    labels = len(a[3])
    pairs = len(a[7])
    shapes = [
        (n, 3),
        (n, 96, 16),
        (n + 1,),
        (labels,),
        (labels, 3),
        (labels, 96),
        (n + 1,),
        (pairs,),
        (pairs,),
        (pairs, 16),
    ]
    types = ["f", "f", "i4", "i4", "f", "i1", "i4", "i4", "f", "f"]
    if p.shape != (len(w), 36) or groups < 1 or n < 1 or threads < 1:
        raise ValueError("Bad selector parameters")
    for arr, shape, dtype in zip(a, shapes, types, strict=True):
        if (
            arr.shape != shape
            or arr.dtype != np.dtype(dtype)
            or not arr.flags.c_contiguous
        ):
            raise ValueError("Invalid candidate bank or probe shape")
    for off, cls in [(a[2], a[3]), (a[6], a[7])]:
        if (
            off[0] != 0
            or np.any(np.diff(off) < 0)
            or off[-1] != len(cls)
            or np.any((cls < 0) | (cls >= groups))
        ):
            raise ValueError("Invalid panel rows")
    f = ct.CDLL(str(NATIVE("policy_eval"))).measure
    f.restype = ct.c_int
    f.argtypes = [ct.c_int] * 4 + [ct.c_void_p] * 12
    result = f(len(p), n, groups, threads, *[x.ctypes.data for x in [p] + a + [q]])
    if result:
        raise RuntimeError("Candidate policy evaluation failed")
    return q


def grid(power, seed=12173):
    # Vary candidate support, broad/endpoint disagreement and contrast. Fixed control
    # has independent weights in the same family and the same search budget.
    d = qmc.Sobol(36, scramble=True, seed=seed).random_base2(power)
    lo = np.array(
        [
            0.06,
            0.15,
            0.0,
            -0.15,
            -0.1,
            -0.12,
            -0.12,
            -0.14,
            -0.4,
            -0.11,
            -0.09,
            -0.16,
            -0.08,
            -0.09,
            -0.09,
            -0.09,
        ]
    )
    hi = np.array(
        [
            0.65,
            1.0,
            0.58,
            0.27,
            0.3,
            0.28,
            0.29,
            0.25,
            0.22,
            0.16,
            0.32,
            0.35,
            0.09,
            0.22,
            0.20,
            0.14,
        ]
    )
    slo = np.array(
        [
            0.19,
            -0.1,
            -0.2,
            -0.12,
            -0.13,
            0.03,
            0.0,
            -0.11,
            -0.49,
            -0.24,
            -0.12,
            -0.14,
            -0.11,
            -0.1,
            -0.12,
            -0.07,
        ]
    )
    shi = np.array(
        [
            0.96,
            0.23,
            0.17,
            0.25,
            0.28,
            0.7,
            0.75,
            0.47,
            0.18,
            0.22,
            0.31,
            0.48,
            0.13,
            0.24,
            0.22,
            0.14,
        ]
    )
    p = np.r_[[-1.4, 0.7, -1.95, -0.73], lo, slo]
    r = np.r_[[1.4, 4.7, 1.95, 0.88], hi, shi]
    choices = p + d * (r - p)

    def normalize(w):
        w[:, :7] /= np.sum(w[:, :7], axis=1, keepdims=True).clip(0.42)

    normalize(choices[:, 4:20])
    normalize(choices[:, 20:36])
    fixed = choices.copy()
    a = d[:, 0:1]
    fixed[:, 4:20] = fixed[:, 20:] = (1 - a) * choices[:, 4:20] + a * choices[:, 20:]
    fixed[:, :4] = 0
    return np.r_[fixed, choices].astype("f")


def objective(x, policy="balanced"):
    a, b, c, d, e = x.T
    if policy == "rank":
        return a + 0.07 * b + 0.12 * d
    if policy == "active":
        return 0.43 * a + 0.4 * d + 0.06 * b - 0.13 * c
    return a + 0.05 * b - 0.045 * c + 0.22 * d


def statistics(p, r):
    w = np.concatenate(r[:2], axis=1)
    papers = r[2]
    u = w.mean(1)
    v = papers.mean(1)
    table = {}
    for a, b in [("papers", v), ("screens", u)]:
        for j, field in enumerate(["map10", "hit1", "weak10", "pref", "hit10"]):
            table[field + "_" + a] = b[:, j]
    for lab in ["balanced", "rank", "active"]:
        table[lab] = (objective(u, lab) + objective(v, lab)) / 2.0
        table[lab + "_papers"] = objective(v, lab)
        table[lab + "_screens"] = objective(u, lab)
    return pd.DataFrame(table).assign(
        fit=np.where(np.abs(p[:, 1]) > 0, "dynamic", "fixed")
    )


def run(bank, k, threads=2):
    power = 10
    rounds = 3
    tic = time.time()
    data = []
    for ds in ("screens", "dm", "23"):
        a = prep(bank, k, ds)
        print(k, ds, a[0], round(time.time() - tic, 1))
        data.append(a)
        gc.collect()
    g = grid(int(power))
    rng = np.random.default_rng(1982)
    scores = []
    params = []

    def cascade(w, stage):
        sub = []
        for start in range(0, len(w), 128):
            z = w[start : start + 128]
            rr = [engine(a, z, int(threads)) for a in data]
            sub.append(statistics(z, rr))
            if start % 512 == 0:
                print(k, stage, start, len(w), round(time.time() - tic, 1))
        y = pd.concat(sub, ignore_index=True)
        params.append(w)
        scores.append(y.assign(stage=stage))
        print(
            k,
            stage,
            y.groupby("fit")[
                ["balanced", "rank", "active", "map10_screens", "map10_papers"]
            ]
            .max()
            .round(5)
            .to_string(),
        )

    cascade(g, 0)
    cols = ["balanced", "rank", "balanced_papers", "rank_screens"]
    for j in range(int(rounds)):
        p = np.vstack(params)
        t = pd.concat(scores, ignore_index=True)
        mutants = []
        for mode in ["dynamic", "fixed"]:
            use = t[t.fit == mode]
            for key in cols:
                idx = use.nlargest(32, key).index.to_numpy()
                left, right = rng.choice(idx, (2, 96))
                r = rng.random((len(left), 1))
                mutant = r * p[left] + (1.0 - r) * p[right]
                mutant += (
                    (0.28 * 0.73**j) * rng.normal(size=mutant.shape) * p.std(axis=0)
                )
                if mode == "fixed":
                    mutant[:, :4] = 0.0
                    mutant[:, 20:] = mutant[:, 4:20]
                mutants.append(mutant)
        cascade(np.vstack(mutants).astype("f"), j + 1)
    pars = np.vstack(params)
    t = pd.concat(scores, ignore_index=True).rename_axis("index").reset_index()

    return t, pars


def winners(k, t, pars):
    chosen = {}
    for mode in ("dynamic", "fixed"):
        ix = int(t.loc[t.fit == mode, "rank"].idxmax())
        name = ("aigis_" if mode == "dynamic" else "fixed_") + k
        chosen[name] = dict(
            proposal=ix,
            coef=pars[ix].tolist(),
            development={
                c: float(t.loc[ix, c])
                for c in t
                if c.startswith(("map10_", "pref_", "weak10_", "hit1_"))
            },
        )
    return chosen
