"""Transport predicted evidence over an explicitly supplied series of unlabelled SMILES.

The donor predictions are fixed throughout. Walking farther changes the weights on donors,
never their labels or scores. Walks exclude returns to equivalent Morgan fingerprints.
"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix, diags, vstack
from scipy.special import expit, softmax

from .series import TARGETS, donor


@dataclass(frozen=True)
class Transfer:
    """Configuration for an optional multi-step update. The strength is on the raw logit scale."""

    horizon: int = 48
    confidence: str = "full"
    response: float = 3.0
    sharpening: str = "recursive"

    def __post_init__(self):
        if self.horizon not in (3, 6, 12, 24, 48, 96):
            raise ValueError("Use a supported horizon of three times a power of two")
        if self.confidence not in ("full", "local", "dense", "target"):
            raise ValueError("Unknown neighbourhood confidence rule")
        if self.sharpening not in ("initial", "recursive"):
            raise ValueError("Unknown sharpening rule")
        if not np.isfinite(self.response) or self.response < 0:
            raise ValueError("Response strength must be finite and nonnegative")


def _signature(fp):
    keys = np.ascontiguousarray(fp[:, 0, :]).view("V256").reshape(-1)
    return np.unique(keys, return_inverse=True)[1].reshape(-1)


def _link(j, w):
    valid = j >= 0
    i, k = np.nonzero(valid)
    # Row order is the original descending similarity order.
    return csr_matrix(
        (
            w[i, k].astype("f"),
            j[i, k].astype("i4"),
            np.r_[0, valid.sum(1).cumsum()].astype("i4"),
        ),
        shape=(len(j), len(j)),
    )


def _overlap(rows, cols, left, right):
    z = np.empty(len(rows), "f")
    for i in range(0, len(rows), 40000):
        piece = slice(i, i + 40000)
        z[piece] = np.ravel(left[rows[piece]].multiply(right[cols[piece]]).sum(1))
    return z


def _filter(A, identity, first, width):
    A = A.tocsr()
    if width is not None:
        A.data[A.data < 1.0e-5] = 0.0
        A.eliminate_zeros()
        for i in np.flatnonzero(np.diff(A.indptr) > width):
            s, t = A.indptr[i : i + 2]
            v = A.data[s:t]
            v[np.argpartition(v, len(v) - width)[: len(v) - width]] = 0.0
    query = np.repeat(identity[first : first + A.shape[0]], np.diff(A.indptr))
    A.data[query == identity[A.indices]] = 0.0
    A.eliminate_zeros()
    return (diags(1.0 / np.asarray(A.sum(1)).ravel().clip(1.0e-8)) @ A).tocsr()


def _propagate(A, B, identity, *, exponent=1.0, block=256):
    # Chunked sparse product bounds the working set even on large screening libraries.
    pieces = []
    for j in range(0, A.shape[0], block):
        values = A[j : j + block] @ B
        if exponent != 1.0:
            values.data **= exponent
        pieces.append(_filter(values, identity, j, 160))
    return vstack(pieces, format="csr")


def operators(graph, component, measure, identity, config):
    """Build first-neighbour and longer-range operators, including their reliability."""
    j, s = graph
    n = len(j)
    if (
        not n
        or j.ndim != 2
        or j.dtype.kind not in "iu"
        or j.shape != s.shape
        or min(j.shape) < 1
        or j.min() < -1
        or j.max() >= n
        or component.shape != s.shape
        or measure.shape != s.shape
        or identity.shape != (n,)
        or not np.isfinite(s).all()
        or not np.isfinite(component).all()
        or not np.isfinite(measure).all()
        or np.any((component < 0) | (component > 1))
        or np.any((measure < 0) | (measure > 1))
    ):
        raise ValueError("Invalid graph, predictions or molecule identities")
    i, k = np.where(j >= 0)
    t = j[i, k]
    if np.any(identity[i] == identity[t]):
        raise ValueError("Self or duplicate structure edge")
    s = np.where(j >= 0, s, -100.0)
    component = np.where(j >= 0, component, 0.0)
    measure = np.where(j >= 0, measure, 0.0)
    similarity = softmax(12.0 * s, 1) * np.sqrt(0.001 + component)
    similarity /= np.maximum(1.0e-6, np.sqrt(np.sum(similarity**2, 1))[:, None])
    basis = _link(j, similarity)
    overlap = np.zeros_like(s)
    overlap[i, k] = _overlap(i, t, basis, basis)
    direct = _link(j, softmax(7.0 * s + np.log(0.0001 + measure), 1))
    weights = softmax(
        3.0 * s + 2.0 * np.log(0.06 + component) + 0.45 * np.log(0.18 + overlap), 1
    )
    links = _link(j, weights)
    # The initial neighbourhood is reliable when a step via a peer stays in the
    # initial high-probability component. This uses predicted relationships only.
    stay = np.zeros_like(s)
    stay[i, k] = _overlap(i, t, _link(j, component), links)
    coherence = (stay * weights).sum(1)
    quality = np.sum(softmax(8.0 * s, 1) * measure.clip(0.0001), 1)
    trust = expit(13.0 * (s[:, 0] - 0.58)) * np.sqrt(quality)
    support = expit(9.0 * (coherence - 0.35)) * np.sqrt(quality)
    if config.sharpening == "initial":
        links.data **= 1.35
        links = _filter(links, identity, 0, None)
    two = _propagate(links, links, identity)
    long = _propagate(two, links, identity)
    h = 3
    while h < config.horizon:
        long = _propagate(
            long,
            long,
            identity,
            exponent=1.18 if config.sharpening == "recursive" else 1.0,
        )
        h *= 2
    # No eligible round trip exists for a two-member series.
    support *= np.diff(long.indptr) > 0
    return direct, long, trust, support


def _support(q):
    return 1.0 / np.asarray(q.multiply(q).sum(1)).ravel().clip(1.0e-7)


def _target_matrix(ids, valid, x):
    i, j = np.nonzero(valid)
    out = csr_matrix((x[i, j], (i, ids[i, j])), shape=(len(ids), TARGETS))
    out.eliminate_zeros()
    return out


def _values(M, V, ids):
    return (M @ V).toarray()[np.arange(len(ids))[:, None], ids.clip(min=0)] * (ids >= 0)


class Exchange:
    """Build the global query graph once and return small blocks of target updates."""

    def __init__(self, graph, features, packed, base_ids, base, local, edges, config):
        if not isinstance(config, Transfer):
            raise TypeError("Expected a Transfer configuration")
        self.config = config
        self.direct, self.long, self.trust, self.support = operators(
            graph, edges["component"], edges["measure"], _signature(packed), config
        )
        direct_mass = (edges["component"] * edges["measure"] * (graph[0] >= 0)).sum(1)
        self.coverage = -np.expm1(-direct_mass / 10.0)
        history = base_ids.shape[1] == 46
        self.mass, self.scale = (45.0, 2.0) if history else (420.0, 5.0)
        p, t, v = donor(base_ids, base)
        self.scores = tuple(
            csr_matrix((v[:, i], t, p), shape=(len(p) - 1, TARGETS)) for i in range(2)
        )
        core = features["ids"]
        self.marginals = tuple(
            _target_matrix(core, core >= 0, expit(local[key]))
            for key in ("active", "weak")
        )

    def update(self, sl, ids, *, confidence=None):
        if confidence is None:
            confidence = self.config.confidence
        if confidence not in ("full", "local", "dense", "target"):
            raise ValueError("Unknown neighbourhood confidence rule")
        trust = self.trust[sl, None]
        gate = self.support[sl, None]
        a, b = self.direct[sl], self.long[sl]
        neff = _support(b)[:, None]
        original = trust * np.minimum(1.0, _support(a)[:, None] / 2.7) ** 0.40
        relayed = trust * np.minimum(1.0, neff / 2.7) ** 0.40
        delta = np.zeros((*ids.shape, 2), "f")
        for k, score in enumerate(self.scores):
            old = original * np.log1p(self.mass * _values(a, score, ids))
            new = relayed * np.log1p(self.mass * _values(b, score, ids))
            delta[:, :, k] = self.scale * gate * (new - old)
        # This term is positive when a local activity prediction exceeds its
        # corresponding weak prediction. One pseudocount regularises sparse evidence.
        pos, neg = (_values(b, s, ids) for s in self.marginals)
        directional = (
            self.config.response * relayed * (pos - neg) / (pos + neg + 1.0 / self.mass)
        )
        if confidence == "target":
            # The effective number of donors with some predicted evidence for
            # this target discounts a lone strong vote in a large group.
            observed = self.marginals[0] + self.marginals[1]
            pred = _values(b, observed, ids)
            second = _values(b.multiply(b), observed.multiply(observed), ids)
            effective = np.minimum(neff, pred**2 / second.clip(1.0e-9))
            repeats = -np.expm1(-np.maximum(0.0, effective - 1.0) / 6.0)
            mass = self.coverage[sl, None]
            signed = (delta + directional[:, :, None]) - delta
            return (mass**2)[:, :, None] * delta + (1.5 * repeats * (mass**1.5) * gate)[
                :, :, None
            ] * signed
        if confidence != "full":
            directional *= gate
        delta += directional[:, :, None]
        if confidence == "dense":
            delta *= (1.0 - np.exp(-np.maximum(0.0, neff - 1.0) / 8.0))[:, :, None]
        return delta
