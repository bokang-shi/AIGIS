"""Represent a local drug neighbourhood by the publications and measurements behind it."""

from .broadbank import PUB
from .broadbank import SPLIT
from .broadbank import T
from .portbank import read0
from functools import lru_cache
import numpy as np

EVID = PUB / "support"


@lru_cache(1)
def load(era):
    x = read0(EVID / f"evidence_{era}.npz")
    assert np.array_equal(x["reference"], np.load(SPLIT)[era])
    return x


def additional(era, a, ix, pair):
    k = 192
    z = load(era)
    n, width = ix.shape
    q = pair["index"][:, :k].ravel()
    d = a.indptr[q + 1] - a.indptr[q]
    active = np.repeat(np.arange(len(q)), d)
    pos = (a.indptr[q] - np.cumsum(d) + d)[active] + np.arange(len(active))
    row = active // k
    rank = active % k
    t = a.indices[pos]
    # Match sparse evidence by nominated target, with no information about the query's assay.
    key = np.full((n, T), -1, "i4")
    key[np.arange(n)[:, None], ix] = np.arange(n * width).reshape(n, width)
    bins = key[row, t]
    keep = bins >= 0
    bins = bins[keep]
    pos = pos[keep]
    row = row[keep]
    rank = rank[keep]
    sim = pair["sim"][row, rank]
    support = np.exp(16 * (sim - pair["sim"][row, 0])) / np.sqrt(d[active[keep]])
    docs = z["doc"][pos].astype("i8")
    names = z["cols"].tolist()

    def total(v):
        return np.bincount(bins, v, minlength=n * width).reshape(ix.shape).astype("f")

    def peak(v):
        x = np.zeros(n * width, "f")
        np.maximum.at(x, bins, v.astype("f"))
        return x.reshape(ix.shape)

    mass = total(support)
    prod = {}
    # Independent-series summaries. If 20 close ligands belong to one paper,
    # the maximum support from that paper counts once in the vote.
    groups, g = np.unique(bins.astype("i8") * 5000000 + docs, return_inverse=True)
    mx = np.zeros(len(groups), "f")
    np.maximum.at(mx, g, support)
    rr = groups // 5000000
    doc_mass = np.bincount(rr, weights=mx, minlength=n * width).reshape(n, width)
    doc_peak = np.zeros(n * width, "f")
    np.maximum.at(doc_peak, rr, mx)
    prod["study_repeat"] = np.log1p(
        np.bincount(rr, minlength=n * width).reshape(ix.shape)
    )
    prod["study_vote"] = doc_mass
    prod["study_second"] = doc_mass - doc_peak.reshape(ix.shape)
    prod["study_inflation"] = doc_mass / (mass + 0.001)
    # Target-level background and local evidence are deliberately separate.
    for j, k in enumerate(names):
        feat = z["x"][pos, j]
        group = (
            "dose_"
            if k
            in (
                "affinity",
                "power",
                "best",
                "measured",
                "weakproxy",
                "relative",
                "mixture",
                "atleast",
                "specific",
                "sole_strong",
            )
            else "study_"
        )
        if k == "weakproxy":
            continue
        if k not in (
            "sole_strong",
            "old",
            "lone",
            "mixture",
            "binding",
            "assay_size",
            "best",
        ):
            prod[group + "global_" + k] = z["means"][ix, j]
        prod[group + "local_" + k] = total(support * feat) / (mass + 0.003)
        if k in (
            "affinity",
            "power",
            "core",
            "fresh",
            "single",
            "best",
            "atleast",
            "specific",
            "sole_strong",
            "multiple",
        ):
            prod[group + "top_" + k] = peak(feat * sim)
            prod[group + "sum_" + k] = total(feat * support)
    fields = np.stack(list(prod.values()), axis=2).astype("f")
    assert np.isfinite(fields).all()
    return fields, list(prod)
