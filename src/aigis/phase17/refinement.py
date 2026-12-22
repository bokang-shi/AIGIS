"""Optional, evidence-level refinement within stages four and five.

Each row is a separate molecule. Candidate columns in the two molecular banks
can differ. All target IDs refer to the same versioned, zero-based catalogue.
The functions take predictions, never query outcomes.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, log_expit


def _ids(values, eligible, n, width):
    ids = np.asarray(values)
    if (
        ids.shape != (n, width)
        or not n
        or ids.dtype.kind not in "iu"
        or ids.min() < 0
        or ids.max() >= len(eligible)
        or not eligible[ids].all()
        or np.any(np.diff(np.sort(ids.astype("i8"), 1), axis=1) == 0)
    ):
        raise ValueError("Expected distinct eligible catalogue IDs in each row")
    return ids.astype(np.int32, copy=False)


def _matrix(values, shape):
    a = np.asarray(values, dtype=np.float32)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError("A score panel has a different shape or non-finite values")
    return a


def _take(a, columns):
    return np.take_along_axis(a, columns.clip(min=0), axis=1)


def _locate(ids, panel):
    # Match by target, including when an incumbent is absent from the panel.
    out = np.empty(ids.shape, dtype=np.int32)
    for i in range(0, len(ids), 1024):
        rows = slice(i, i + 1024)
        match = ids[rows, :, None] == panel[rows, None, :]
        out[rows] = np.where(match.any(2), match.argmax(2), -1)
    return out


def _center(a):
    return (a - np.partition(a, -10, axis=1)[:, -10, None]).clip(-10, 12)


def _rerank(order, ids, value, weight):
    locations = _locate(order, ids)
    seen = locations >= 0
    scores = _take(value, locations)
    pivot = scores[np.arange(len(order)), seen.argmax(1)]
    priority = -np.log(np.arange(1, 11, dtype="f"))
    priority = priority + weight * (scores - pivot[:, None]).clip(-7, 7)
    ranked = np.argsort(-np.where(seen, priority, -np.inf), axis=1, kind="stable")
    # Only reorder slots which have a score. Missing IDs stay in their slots.
    selected = _take(ranked, seen.cumsum(1) - 1)
    return np.where(seen, _take(order, selected), order)


def _review(order, ids, merit, support, *, margin, votes, risk=None, agreement=None):
    """Match up to two challengers with the least supported exchangeable slots."""
    loc = _locate(order, ids)
    present = loc >= 0
    used = np.zeros(ids.shape, dtype=bool)
    i, j = np.where(present)
    used[i, loc[i, j]] = True
    prior = np.where(present, _take(merit, loc), np.inf)
    if agreement is not None:
        prior = prior + 0.55 * agreement
    weakest = 5 + np.argsort(prior[:, 5:], axis=1, kind="stable")[:, :2]
    best = np.argsort(-np.where(used, -np.inf, merit), axis=1, kind="stable")[:, :2]
    target = _take(loc, weakest)
    accept = (_take(merit, best) - _take(prior, weakest) > margin)
    accept &= ~_take(used, best) & _take(present, weakest)
    margins = np.stack([_take(s, best) - _take(s, target) for s in support])
    accept &= (margins > 0).sum(0) >= votes
    if risk is not None:
        accept &= _take(risk, target) - _take(risk, best) > 0.45
    # The second exchange can only follow an accepted first exchange.
    accepted = np.logical_and.accumulate(accept, axis=1)
    slots = np.sort(np.where(accepted, weakest, 10), axis=1)
    row, col = np.where(slots < 10)
    out = order.copy()
    out[row, slots[row, col]] = ids[row, best[row, col]]
    return out


@dataclass(frozen=True)
class Evidence:
    """Aligned, out-of-sample candidate scores used for both prediction modes.

    Use from_scores to validate and align the native model outputs. The full
    set score remains on its own ID axis to preserve its order information.
    """

    eligible: np.ndarray
    ids: np.ndarray
    full_ids: np.ndarray
    full_set: np.ndarray
    leader: np.ndarray
    recovery: np.ndarray
    front: np.ndarray
    dual: np.ndarray
    cross: np.ndarray
    risk: np.ndarray
    admission: np.ndarray
    collaborative: np.ndarray

    @classmethod
    def from_scores(cls, *, eligible, ids, full_ids, adapted, full, fusion, pairs, similarity):
        """Build scores from named 48-column model outputs on a common query axis.

        Set, attention and tree utilities are centred on their native tenth
        scores. Weakness, pairwise and fusion heads supply raw margins.
        """
        mask = np.asarray(eligible)
        if mask.ndim != 1 or mask.dtype != bool or not np.any(mask):
            raise ValueError("Supply a Boolean catalogue eligibility mask")
        n = len(ids)
        a = _ids(ids, mask, n, 48)
        b = _ids(full_ids, mask, n, 48)
        index = _locate(a, b)

        def get(bank, name):
            return _matrix(bank[name], a.shape)

        def align(name, fallback):
            return np.where(index >= 0, _take(get(full, name), index), fallback)

        def head(name):
            return _center(get(fusion, name))

        attention = get(adapted, "attention")
        leader = 0.70 * attention + 0.30 * _center(get(pairs, "first"))
        alternate = align("set", attention)
        dual = 0.67 * alternate + 0.33 * attention
        weak = get(adapted, "weak_margin")
        risk = 0.40 * get(fusion, "weak") + 0.25 * weak + 0.35 * align("weak_margin", weak)
        observed = _center(get(fusion, "observed") + log_expit(get(fusion, "response")))
        front = (
            0.42 * head("active") + 0.26 * observed
            + 0.20 * head("rank") + 0.12 * head("selective")
        )
        weak_rank = get(adapted, "selectivity")
        balanced = align("selectivity", weak_rank)
        distance = align("distance", balanced)
        cross = 0.53 * balanced + 0.30 * weak_rank + 0.17 * distance
        tail = get(adapted, "tail")
        recovery = (
            0.40 * tail + 0.20 * get(adapted, "recall")
            + 0.25 * get(adapted, "coverage") + 0.15 * align("admission", tail)
        )
        merit = 0.34 * recovery + 0.23 * front + 0.24 * cross + 0.19 * dual
        far = expit(18 * (0.42 - _matrix(similarity, (n, 1))))
        gate = merit + far * (0.33 * distance + 0.15 * alternate - 0.48 * merit)
        conditional = 0.50 * head("selective") + 0.32 * observed + 0.18 * head("lower")
        collaborative = 0.50 * gate + 0.25 * conditional + 0.25 * recovery
        admission = 0.85 * gate + 0.15 * _center(get(pairs, "tail")) - 0.05 * _center(risk)
        return cls(
            mask, a, b, get(full, "set"), leader, recovery, front, dual,
            cross, risk, admission, collaborative,
        )

    def _order(self, prior):
        return _ids(prior, self.eligible, len(self.ids), 10)

    @property
    def _support(self):
        return self.recovery, self.front, self.dual, self.cross

    def _promote(self, prior, start, allowed, margin):
        first = _rerank(prior, self.ids, self.leader, 0.10)[:, :1]
        incoming = _locate(first, self.full_ids)
        old = _locate(prior[:, :1], self.full_ids)
        gap = _take(self.full_set, incoming) - _take(self.full_set, old)
        promote = (incoming >= 0) & (old >= 0) & (gap > margin) & allowed
        priority = ((start == first) & promote).astype(int)
        return _take(start, np.argsort(-priority, axis=1, kind="stable"))

    def independent(self, prior, *, rerank=True):
        """Review one row at a time. Disable reranking to keep the original top five."""
        if not isinstance(rerank, bool):
            raise ValueError("Choose whether to rerank using a Boolean")
        prior = self._order(prior)
        ordered = prior
        if rerank:
            ordered = _rerank(prior, self.full_ids, self.full_set, 0.1000717)
            ordered = self._promote(prior, ordered, True, 0.0)
        return _review(
            ordered, self.ids, self.admission, self._support, margin=0.75, votes=3
        )

    def joint(self, primary, alternative, *, groups, packed, graph, language):
        """Refine two existing Joint Prediction orders on the same library partition."""
        prior = self._order(primary)
        other = self._order(alternative)
        votes, nearest = _library_support(self, groups, packed, graph, language)
        ordered = _rerank(prior, self.ids, self.dual, 0.06)
        ordered = self._promote(prior, ordered, nearest < 0.54, 1.5)
        shared = (ordered[:, :, None] == other[:, None, :]).any(2)
        return _review(
            ordered, self.ids, self.collaborative + 1.20 * votes, self._support,
            margin=0.10, votes=2, risk=self.risk, agreement=shared,
        )


def _norm(x):
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1.0e-6)


def _library_support(evidence, groups, packed, graph, language):
    """Transfer candidate support from up to 16 similar, non-identical library peers."""
    from scipy.sparse import csr_matrix

    n = len(evidence.ids)
    groups = np.asarray(groups)
    packed = np.asarray(packed)
    if groups.shape != (n,) or groups.dtype.kind not in "iu" or groups.min() < 0:
        raise ValueError("Supply a nonnegative library ID for each query")
    if packed.ndim != 3 or packed.shape[:2] != (n, 5) or packed.dtype != np.uint8:
        raise ValueError("Expected five packed fingerprints per query")
    if not packed.shape[2]:
        raise ValueError("Empty fingerprints")
    views = [_norm(np.unpackbits(packed[:, j], axis=1)) for j in range(5)]
    for value in (graph, language):
        if np.ndim(value) != 2 or len(value) != n or not np.shape(value)[1]:
            raise ValueError("Expected aligned molecular embeddings")
        x = _matrix(value, np.shape(value))
        views.append(_norm(x))
    signature = np.unique(packed[:, 0], axis=0, return_inverse=True)[1].reshape(-1)
    levels = np.full((n, 16), -10.0, dtype="f")
    peers = np.broadcast_to(np.arange(n)[:, None], levels.shape).copy()
    for group in np.unique(groups):
        rows = np.flatnonzero(groups == group)
        if len(rows) < 2:
            continue
        reps = [x[rows] for x in views]
        for i in (5, 6):
            t = reps[i]
            reps[i] = _norm((t - t.mean(0)) * np.any(t != 0, axis=1, keepdims=True))
        width = min(16, len(rows))
        for j in range(0, len(rows), 512):
            block = slice(j, j + 512)
            chunk = rows[block]
            similarity = np.zeros((len(chunk), len(rows)), dtype="f")
            weights = (0.22, 0.13, 0.09, 0.075, 0.055, 0.26, 0.17)
            for x, weight in zip(reps, weights, strict=True):
                similarity += weight * (x[block] @ x.T)
            same = signature[chunk, None] == signature[None, rows]
            similarity[same] = -10.0
            idx = np.argsort(-similarity, axis=1, kind="stable")[:, :width]
            levels[chunk, :width] = _take(similarity, idx)
            peers[chunk, :width] = rows[idx]

    weights = np.exp(17.0 * (levels - levels[:, :1])) * (levels > 0)
    weights /= weights.sum(1, keepdims=True).clip(min=1)
    graph_op = csr_matrix(
        (weights.ravel(), peers.ravel(), np.arange(n + 1) * 16), shape=(n, n)
    )
    scores = expit(evidence.collaborative - 1.65)
    table = csr_matrix(
        (scores.ravel(), evidence.ids.ravel(), np.arange(n + 1) * 48),
        shape=(n, len(evidence.eligible)),
    )
    support = graph_op @ table
    values = np.asarray(support[np.repeat(np.arange(n), 48), evidence.ids.ravel()])
    trust = expit(15.0 * (levels[:, :1] - 0.49))
    return trust * np.log1p(12 * values.reshape(n, 48)), levels[:, :1]
