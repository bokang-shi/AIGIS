"""Broad/General nominations and 16 candidate-specific protein propagation channels."""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import expit

from ._resources import (
    N,
    T,
    axis,
    directory,
    global_to_shared,
    observations,
    read,
    shared_axis,
    shared_to_wide,
    tissue,
)


KEYS = ("wide_rank", "aigis_expand", "distW", "distC", "distB", "distP23")
RELATIONS = ("seq", "esm", "family", "mf", "pathway", "physical")


def protein_views(root, targets, names=RELATIONS):
    """Read protein-only similarity matrices, checking both target coordinates and order."""
    idx = np.ix_(targets, targets)
    with np.load(tissue(root), allow_pickle=False) as archive:
        if not np.array_equal(archive["idx"], axis(root)[1]):
            raise ValueError("Protein features and candidate catalogue disagree.")
        return {key: archive[key][idx] for key in names}


def structural(root, targets=None):
    """Return fold, homo, function and pathway in the requested global target order."""
    if targets is None:
        targets = shared_axis(root)
    f = protein_views(root, targets)
    for value in f.values():
        np.clip(value, 0, 1, out=value)
    seq = 1.0 - np.exp(-4.4 * f["seq"] ** 1.14)
    fold = 0.28 * seq + 0.40 * f["esm"] ** 2.3 + 0.32 * f["family"] ** 1.5
    chain = np.maximum(f["esm"] ** 4, f["family"] ** 3) * np.sqrt(
        (0.5 * seq + 0.5 * fold).clip(0)
    )
    function = (
        0.50 * f["mf"] ** 2 + 0.25 * f["pathway"] ** 2 + 0.25 * f["physical"] ** 2
    )
    pathway = f["physical"] * (0.42 + 0.24 * f["mf"] + 0.34 * f["pathway"])
    return dict(fold=fold, homo=chain, function=function, pathway=pathway)


def empirical(root):
    """Conditional activities from the two assay banks, keeping endpoints distinct."""
    rev = global_to_shared(root)
    totals = np.zeros((4, T, T), "f")
    counts = np.zeros((2, T), "f")
    for key in ("C", "P23"):
        n, ligand, endpoint, target, active = observations(root, key)
        rows = 2 * ligand + endpoint
        columns = rev[target]

        def incidence(label):
            use = (columns >= 0) & (active == label)
            matrix = csr_matrix(
                (np.ones(use.sum(), "f"), (rows[use], columns[use])),
                shape=(2 * (n + 1), T),
            )
            matrix.data[:] = 1
            return matrix

        positive, weak = incidence(1), incidence(0)
        multiplicity = np.diff(positive.indptr) + np.diff(weak.indptr)
        mass = (1.0 / np.sqrt(multiplicity.clip(1))).astype("f")
        for j, source in enumerate((positive, weak)):
            adj = source.T.multiply(mass[None, :]).tocsr()
            counts[j] += np.asarray(adj.sum(1)).ravel()
            totals[2 * j] += (adj @ positive).toarray()
            totals[2 * j + 1] += (adj @ weak).toarray()

    aa, aw, wa, ww = totals
    joint = aa + aw + wa + ww
    marginal = counts[0] + counts[1]
    activity = aa / np.sqrt(np.multiply.outer(counts[0] + 0.7, counts[0] + 0.7))
    seen = joint / np.sqrt(np.multiply.outer(marginal + 0.7, marginal + 0.7))
    prior = (counts[0] + 1.5) / (marginal + 3.0)
    high = (aa + 4 * prior[None, :]) / (aa + aw + 4.0)
    low = (wa + 4 * prior[None, :]) / (wa + ww + 4.0)
    signed = (high - low) * np.sqrt(
        (aa + aw) * (wa + ww) / ((aa + aw + 3.0) * (wa + ww + 3.0))
    )
    return dict(
        count=counts[0],
        seen=seen,
        activity=activity,
        sign=signed,
        success=high - prior[None, :],
    )


def historical(root, era="all"):
    """Select shared rows and columns from the Broad donor-to-recipient relation bank."""
    data = read(directory(root, "W", era) / "links.npz", "e", "features", "active")
    wide = shared_to_wide(root)
    rev = np.full(len(data["active"]), -1, np.int32)
    rev[wide] = np.arange(T)
    donor, receiver = divmod(data["e"], len(rev))
    i, j = rev[donor], rev[receiver]
    include = (i >= 0) & (j >= 0)
    loc = i[include], j[include]
    features = data["features"][include]

    def matrix(k):
        out = np.zeros((T, T), np.float32)
        out[loc] = features[:, k]
        return out

    return dict(
        activity=matrix(0),
        seen=matrix(1),
        success=matrix(2),
        sign=matrix(3),
        count=data["active"][wide],
    )


def family(links):
    return (
        0.57 * links["fold"]
        + 0.28 * links["homo"]
        + 0.10 * links["function"]
        + 0.05 * links["pathway"]
    )


def _graphs(root, era):
    links = structural(root)
    assay = empirical(root)
    wide = historical(root, era)
    active = np.maximum(wide["activity"], assay["activity"])
    seen = np.maximum(wide["seen"], assay["seen"])
    gain = 0.5 * wide["success"] + 0.5 * assay["success"]
    sign = 0.5 * wide["sign"] + 0.5 * assay["sign"]
    adj = (0.33 * active + 0.67 * seen) * (0.25 + 0.75 * expit(4.0 * gain + 3.0 * sign))
    links.update(
        activity=active, observed=seen, other=gain, contrast=sign, adjusted=adj
    )
    structural_mix = family(links)

    def focused(v):
        sq = v * v
        return sq / np.power(1.5 + sq.sum(0, keepdims=True), 0.48)

    for matrix in links.values():
        np.fill_diagonal(matrix, 0)
    links["specific"] = focused(structural_mix)
    links["empirical"] = focused(0.68 * active + 0.32 * adj)
    links["cross"] = structural_mix * seen * (1 + 0.45 * gain + 0.45 * sign)
    for key, matrix in links.items():
        if not np.isfinite(matrix).all() or np.any(np.diag(matrix) != 0):
            raise ValueError(f"Invalid donor matrix {key!r}.")
    return links, wide["count"]


def _donors(m, first, second):
    best = np.maximum.reduce([m["distB"], m["distC"], m["distP23"]])
    alpha = 0.17 + 0.66 * expit(9 * (m["distW"] - best))
    decay = np.arange(1, 11, dtype="f") ** (-1.44)
    decay /= decay.sum()
    count = len(first)

    def matrix(target, scale):
        weights = (decay[None, :] * scale[:, None]).astype("f")
        return csr_matrix(
            (
                weights.ravel(),
                target[:, :10].ravel(),
                np.arange(0, (count + 1) * 10, 10),
            ),
            shape=(count, T),
        )

    return matrix(first, alpha) + matrix(second, 1.0 - alpha)


def _channels(links, count, donors):
    x = {key: donors @ value for key, value in links.items()}
    x["bio"] = (
        x["specific"] + 0.10 * x["homo"] + 0.035 * x["function"] + 0.018 * x["pathway"]
    )
    x["pharm"] = x["empirical"] + 0.13 * x["activity"] + 0.03 * x["adjusted"]
    x["score"] = x["bio"] + 0.86 * x["pharm"] + 0.25 * x["cross"]
    x["specific_low"] = x["bio"] / (1.0 + np.log1p(count[None, :])) ** 0.60
    return x


def _take(scores, n):
    # Retain the exact Phase XV partition index and stable within-partition ordering.
    pos = np.argpartition(-scores, n, axis=1)[:, :n]
    row = np.arange(len(scores))[:, None]
    return pos[row, np.argsort(-scores[row, pos], axis=1, kind="stable")]


def _nominations(channels, old):
    rows = np.arange(len(old))[:, None]
    score = channels["score"].copy()
    score[rows, old] = -np.inf
    rank = _take(score, 12)
    low = channels["specific_low"].copy()
    low[rows, old] = -np.inf
    low[rows, rank[:, :10]] = -np.inf
    rank[:, 10:] = _take(low, 2)
    return rank[rows, np.argsort(-score[rows, rank], axis=1, kind="stable")]


class GraphNominator:
    """Propose ten graph-ranked and two low-support targets beyond the first 18+18."""

    def __init__(self, root, era="all", block=448):
        self.block = int(block)
        if self.block <= 0:
            raise ValueError("Expected a positive batch size.")
        self.axis = shared_axis(root)
        self.reverse = global_to_shared(root)
        self.links, self.count = _graphs(root, era)
        self.columns = list(self.links) + ["bio", "pharm", "score", "specific_low"]

    def predict(self, m, candidates=None):
        """Return global proposal IDs, their channels and any requested candidate rows.

        m contains wide_rank, aigis_expand and the four dist* vectors. Candidates are
        either local (q, t) coordinates or a padded target matrix with -1 for missing.
        """
        n = len(m["wide_rank"])
        if not n or any(np.shape(m[k]) != (n,) for k in KEYS[2:]):
            raise ValueError("Expected four equally sized query distance vectors.")
        for key in KEYS[:2]:
            v = np.asarray(m[key])
            if (
                v.ndim != 2
                or len(v) != n
                or v.shape[1] < 18
                or v[:, :18].min() < 0
                or v[:, :18].max() >= N
            ):
                raise ValueError(
                    "Each expert must supply 18 or more valid global positions."
                )
        ids = np.empty((n, 12), np.int16)
        x = np.empty((n, 12, len(self.columns)), np.float32)
        if candidates is not None:
            if isinstance(candidates, tuple):
                q, t = map(np.asarray, candidates)
                if q.ndim != 1 or q.shape != t.shape or np.any((q < 0) | (q >= n)):
                    raise ValueError("Invalid candidate query coordinates.")
            else:
                t = np.asarray(candidates)
                if t.ndim != 2 or len(t) != n:
                    raise ValueError("Expected a target matrix with one row per query.")
                q = np.broadcast_to(np.arange(n)[:, None], t.shape)
            if np.any((t < -1) | (t >= N)):
                raise ValueError("Invalid target positions.")
            features = np.zeros((*t.shape, len(self.columns)), "f")
            local = self.reverse[t.clip(min=0)]
            valid = (t >= 0) & (local >= 0)

        for start in range(0, n, self.block):
            stop = min(start + self.block, n)
            sl = slice(start, stop)
            batch = {key: np.ascontiguousarray(m[key][sl]) for key in KEYS}
            first, second = (self.reverse[batch[key][:, :18]] for key in KEYS[:2])
            old = np.column_stack((first, second))
            if np.any(old < 0):
                raise ValueError("Expert targets must belong to the shared catalogue.")
            values = _channels(self.links, self.count, _donors(batch, first, second))
            rank = _nominations(values, old)
            ids[sl] = self.axis[rank]
            row = np.arange(stop - start)[:, None]
            if candidates is not None:
                mask = (q >= start) & (q < stop) & valid
                coords = q[mask] - start, local[mask]
            for j, key in enumerate(self.columns):
                x[sl, :, j] = values[key][row, rank]
                if candidates is not None:
                    features[..., j][mask] = values[key][coords]
        out = dict(
            ids=ids,
            x=x,
            names=list(self.columns),
            score=x[:, :, self.columns.index("score")],
        )
        if candidates is not None:
            out["features"] = features
        return out
