"""Candidate and reference contracts for the two independent witness banks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix


TARGETS = 2637
BANKS = {"23": 0, "public_dev": 1}
BASE = (
    "leader",
    "front",
    "prior",
    "initial",
    "first",
    "sort",
    "measured",
    "record",
    "bio",
    "guard",
    "chem",
    "drug",
)
DISTANCES = ("distW", "distC", "distP23", "distB")
BITCOUNT = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(
    1, dtype=np.uint8
)


def default_location(root):
    return Path(root) / "phase15_promotion_2026-12-20" / "witness" / "full"


def fp_counts(packed):
    counts = np.empty(packed.shape[:2], np.float32)
    for i in range(0, len(counts), 512):
        counts[i : i + 512] = BITCOUNT[packed[i : i + 512]].sum(-1, dtype=np.int32)
    return counts


def rank_evidence(top):
    """A row of 1/sqrt(rank) for each ten-target list."""
    rows = np.repeat(np.arange(len(top)), 10)
    weights = (1.0 / np.sqrt(np.arange(1, 11))).astype(np.float32)
    return csr_matrix(
        (np.tile(weights, len(top)), (rows, top[:, :10].ravel())),
        shape=(len(top), TARGETS),
    )


def _top(values, n):
    a = np.asarray(values)
    if (
        a.ndim != 2
        or len(a) != n
        or a.shape[1] < 10
        or a.dtype.kind not in "iu"
        or np.any((a[:, :10] < 0) | (a[:, :10] >= TARGETS))
        or np.any(np.diff(np.sort(a[:, :10], axis=1), axis=1) == 0)
    ):
        raise ValueError(
            "Each Broad and General ranking needs ten unique valid targets"
        )
    return np.ascontiguousarray(a[:, :10], dtype=np.int16)


def _vector(features, name, size, dtype):
    x = np.asarray(features[name])
    if x.shape != (size,) or not np.all(np.isfinite(x)):
        raise ValueError(f"{name} must be a finite vector of length {size}")
    if np.dtype(dtype).kind in "iu" and x.dtype.kind not in "iu":
        raise ValueError(f"{name} must be integer")
    return x.astype(dtype, copy=False)


@dataclass
class Candidates:
    """Scores on the original ragged pre-pair candidate set, plus the top 32."""

    q: np.ndarray
    t: np.ndarray
    raw: dict
    chosen: np.ndarray
    broad: np.ndarray
    general: np.ndarray
    fp: np.ndarray
    distance: dict
    article: np.ndarray
    group: np.ndarray
    fold: np.ndarray
    bank: np.ndarray

    def __len__(self):
        return len(self.fp)

    @property
    def core(self):
        return self.t[self.chosen]

    @property
    def reference_peak(self):
        return np.maximum.reduce(list(self.distance.values()))

    @classmethod
    def build(cls, features, *, cohort, fold=None, groups=None):
        fp = np.asarray(features["fp"])
        if (
            fp.ndim != 3
            or fp.shape[1:] != (5, 256)
            or fp.dtype != np.uint8
            or not len(fp)
        ):
            raise ValueError(
                "Expected nonempty packed uint8 fingerprints, shape [n, 5, 256]"
            )
        n = len(fp)
        length = len(features["q"])
        q = _vector(features, "q", length, np.int32)
        t = _vector(features, "t", length, np.int32)
        if not length or q[0] != 0 or q[-1] != n - 1 or np.any(q[1:] < q[:-1]):
            raise ValueError("Query IDs must be sorted and numbered from zero")
        count = np.bincount(q, minlength=n)
        if count.min() < 32 or count.max() > TARGETS:
            raise ValueError("Each query needs at least 32 unique pre-pair candidates")
        if (
            np.any((t < 0) | (t >= TARGETS))
            or len(np.unique(q.astype(np.int64) * TARGETS + t)) != length
        ):
            raise ValueError(
                "Pre-pair target IDs must be unique for each query and in catalogue"
            )
        raw = {name: _vector(features, name, length, np.float32) for name in BASE}
        start = np.cumsum(count, dtype=np.int32) - count
        col = np.arange(length, dtype=np.int32) - start[q]
        rows = np.arange(n)[:, None]

        def order(values, return_ids=False):
            mat = np.full((n, count.max()), -1.0e7, np.float32)
            mat[q, col] = values
            ix = np.argsort(-mat, axis=1, kind="stable")
            if return_ids:
                return (start[:, None] + ix[:, :32]).astype(np.int32)
            rev = np.empty_like(ix, dtype=np.int16)
            rev[rows, ix] = np.arange(ix.shape[1])
            return rev[q, col]

        a, b = order(raw["leader"]), order(raw["prior"])
        raw["core"] = -(
            np.minimum(a, b).astype(np.float32)
            + 0.125 * np.log1p(a.astype(np.float32) + b)
        )
        chosen = order(raw["core"], return_ids=True)
        raw.update(
            leaderpos=a,
            priorpos=b,
            source=_vector(features, "source", length, np.int16),
        )
        distance = {name: _vector(features, name, n, np.float32) for name in DISTANCES}
        article = _vector(features, "article", n, np.float32)
        if np.any((article < 0) | (article > 1)):
            raise ValueError("article is the estimated article probability")
        if isinstance(cohort, str):
            if cohort not in BANKS:
                raise ValueError(f"cohort must be one of {tuple(BANKS)}")
            cohort = BANKS[cohort]
        group = features.get("group", -1) if groups is None else groups

        def vector(x):
            return np.broadcast_to(np.asarray(x, dtype=np.int32), (n,)).copy()

        bank = vector(cohort)
        if not np.isin(bank, list(BANKS.values())).all():
            raise ValueError("Invalid donor bank")
        return cls(
            q,
            t.astype(np.int16),
            raw,
            chosen,
            _top(features["broad"], n),
            _top(features["general"], n),
            np.ascontiguousarray(fp),
            distance,
            article,
            vector(group),
            vector(-1 if fold is None else fold),
            bank,
        )

    def take(self, idx):
        """Slice complete candidate panels, preserving order even for nonconsecutive rows."""
        idx = np.asarray(idx, dtype=np.int32).ravel()
        start = np.searchsorted(self.q, idx)
        count = np.searchsorted(self.q, idx, side="right") - start
        local = np.repeat(np.arange(len(idx), dtype=np.int32), count)
        off = start - (count.cumsum() - count)
        flat = np.arange(len(local)) + off[local]
        return Candidates(
            local,
            self.t[flat],
            {k: x[flat] for k, x in self.raw.items()},
            (self.chosen[idx] - off[:, None]).astype(np.int32),
            self.broad[idx],
            self.general[idx],
            self.fp[idx],
            {k: x[idx] for k, x in self.distance.items()},
            self.article[idx],
            self.group[idx],
            self.fold[idx],
            self.bank[idx],
        )


def _sparse(payload, name, m):
    for key in ("data", "indices", "indptr"):
        payload[f"{name}_{key}"] = getattr(m, key)


@dataclass
class History:
    """Private donor evidence. Query labels have no place in Candidates."""

    fp: np.ndarray
    broad: np.ndarray
    general: np.ndarray
    heads: np.ndarray
    group: np.ndarray
    fold: np.ndarray
    bank: np.ndarray
    leader: np.ndarray
    front: np.ndarray
    key: np.ndarray
    eligible: np.ndarray
    support: np.ndarray
    pos: csr_matrix
    neg: csr_matrix
    graphs: dict

    def __len__(self):
        return len(self.fp)

    def __post_init__(self):
        if self.eligible.shape != (TARGETS,) or self.support.shape != (TARGETS,):
            raise ValueError("Incompatible target axes")
        if self.pos.shape != (len(self), TARGETS) or self.neg.shape != self.pos.shape:
            raise ValueError("Incompatible response bank")
        if (
            self.pos.multiply(self.neg).nnz
            or np.any(self.fold < 0)
            or np.any(self.group < 0)
        ):
            raise ValueError("Check donor labels and group assignments")
        if not len(self.key) or np.any(self.key[1:] <= self.key[:-1]):
            raise ValueError("Expected a sorted donor-candidate index")
        self.counts = fp_counts(self.fp)
        self.bc = rank_evidence(self.broad)
        self.gc = rank_evidence(self.general)
        self.known = ((self.bc + self.gc) > 0).astype(np.float32)
        self.surprise = self.pos - self.pos.multiply(self.known)
        self.error = self.neg.multiply(self.known)
        self.headmass = rank_evidence(self.heads)
        self.npos = np.diff(self.pos.indptr)
        self.nneg = np.diff(self.neg.indptr)

    @classmethod
    def build(cls, batch, pos, neg, eligible, support, graphs):
        keys = batch.q.astype(np.int64) * TARGETS + batch.t
        order = np.argsort(keys)
        pos = (pos > 0).astype(np.float32)
        neg = (neg > 0).astype(np.float32)
        neg = neg - neg.multiply(pos)
        neg.eliminate_zeros()
        return cls(
            batch.fp,
            batch.broad,
            batch.general,
            batch.core[:, :10].copy(),
            batch.group,
            batch.fold,
            batch.bank,
            batch.raw["leader"][order],
            batch.raw["front"][order],
            keys[order],
            np.asarray(eligible, bool),
            np.asarray(support),
            pos,
            neg,
            graphs,
        )

    def save(self, path):
        payload = {
            k: getattr(self, k)
            for k in self.__dataclass_fields__
            if k not in ("pos", "neg", "graphs")
        }
        payload["format_version"] = np.int32(1)
        _sparse(payload, "pos", self.pos)
        _sparse(payload, "neg", self.neg)
        for k, m in self.graphs.items():
            _sparse(payload, k, m)
        with Path(path).open("xb") as file:
            np.savez_compressed(file, **payload)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            if data["format_version"].item() != 1:
                raise ValueError("Unknown donor history version")

            def matrix(k, n):
                parts = tuple(
                    data[k + "_" + part] for part in ("data", "indices", "indptr")
                )
                return csr_matrix(parts, shape=(n, TARGETS))

            stored = {
                k: data[k]
                for k in cls.__dataclass_fields__
                if k not in ("pos", "neg", "graphs")
            }
            n = len(stored["fp"])
            return cls(
                **stored,
                pos=matrix("pos", n),
                neg=matrix("neg", n),
                graphs={k: matrix(k, TARGETS) for k in ("struct", "function")},
            )
