"""Exact conditional exchange for ranked target lists. NumPy only."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ExchangeResult:
    """Macro metrics over queries with a positive record. Hits are total counts."""

    queries: int
    excluded: int
    groups: int
    exchangeable: int
    map_at_k: float
    expected_map_at_k: float
    hits: int
    expected_hits: float
    recall_at_k: float
    expected_recall_at_k: float

    @property
    def excess_map_at_k(self):
        """Observed MAP minus the mean over all matched, non-self partners."""
        return self.map_at_k - self.expected_map_at_k


def _integers(x, ndim):
    v = np.asarray(x)
    if (
        v.ndim != ndim
        or v.dtype.kind not in "iu"
        or np.any(v < 0)
        or (v.size and int(v.max()) > np.iinfo(np.int64).max)
    ):
        raise ValueError("Use nonnegative integer indices.")
    return v.astype(np.int64, copy=False)


def _lookup(keys, weights):
    unique, ix = np.unique(keys, return_inverse=True)
    amounts = np.bincount(ix.ravel(), weights=weights)

    def gather(other):
        i = np.minimum(np.searchsorted(unique, other), len(unique) - 1)
        return np.where(unique[i] == other, amounts[i], 0.0)

    return gather


def _aggregate_contrasts(
    target,
    row,
    group,
    label_count,
    width,
    *,
    predictions,
    slots,
    fixed_hit,
    denominator,
):
    """Sum scores over every eligible recipient of each donor ranking."""
    n, k = slots.shape
    keys = group[row] * width + target
    count = _lookup(keys, None)
    mean_recall = _lookup(keys, 1.0 / label_count[row])
    # Ordered pairs of positives, including a diagonal for each positive.
    # O(sum_i |Y_i|^2) temporary keys. Intended for sparse target lists.
    repeats = label_count[row]
    left = np.repeat(np.arange(len(row)), repeats)
    right = (
        np.arange(len(left))
        - np.repeat(repeats.cumsum() - repeats, repeats)
        + (label_count.cumsum() - label_count)[row[left]]
    )
    cooccurrence = _lookup(
        keys[left] * width + target[right], 1.0 / denominator[row[left]]
    )
    del left, right

    hits = np.zeros(n)
    recall = np.zeros(n)
    ap = np.zeros(n)
    # A positive at a fixed rank can also contribute to precision at a
    # later movable rank, or have its own precision changed by an earlier one.
    earlier = fixed_hit.cumsum(1)
    reciprocal = fixed_hit / np.arange(1, k + 1)
    later = reciprocal[:, ::-1].cumsum(1)[:, ::-1]
    fixed_positives = fixed_hit.any()

    for j in range(k):
        idx = np.flatnonzero(slots[:, j])
        if not len(idx):
            continue
        token = group[idx] * width + predictions[idx, j]
        hits[idx] += count(token)
        recall[idx] += mean_recall(token)
        a, b = np.nonzero(slots[idx, : j + 1])
        pair = token[a] * width + predictions[idx[a], b]
        ap[idx] += np.bincount(a, weights=cooccurrence(pair), minlength=len(idx)) / (
            j + 1
        )
        if fixed_positives:
            cross = (earlier[:, j] / (j + 1) + later[:, j]) / denominator
            ap[idx] += _lookup(keys, cross[row])(token)
    return np.stack((ap, hits, recall), axis=1)


def conditional_exchange(
    rankings, positive_query, positive_target, *, movable=None, strata=None
):
    """Compare top-K predictions with the exact within-group exchange reference.

    rankings is [n_queries, K] with unique target IDs per row. The positive
    arrays give paired zero-based query indices and target IDs. Query-target
    pairs must be unique. Rows without a positive leave both the statistic
    and the exchange pool.

    movable optionally marks the positions whose predictions are exchanged.
    It is a boolean array of the same shape as rankings, defaulting to all
    positions. Group by the *exact* mask and optionally by one extra integer
    or string stratum per row. Within a group, fixed and movable target pools
    must be disjoint, so all exchanged rankings remain valid.

    Every query receives the movable predictions of a uniformly chosen
    different query from the group. Singletons keep their own ranking.
    The expectation is exact. It is a conditional reference, not a p-value.
    Average precision uses min(K, number of positives) as the denominator.
    """
    ranks = _integers(rankings, 2)
    idx = _integers(positive_query, 1)
    targets = _integers(positive_target, 1)
    n, k = ranks.shape
    if n == 0 or k == 0 or len(idx) == 0 or len(idx) != len(targets) or idx.max() >= n:
        raise ValueError("Provide rankings and at least one aligned positive.")
    if np.any(np.diff(np.sort(ranks, axis=1), axis=1) == 0):
        raise ValueError("Each ranking must contain distinct targets.")
    slots = np.ones_like(ranks, bool) if movable is None else np.asarray(movable)
    if slots.dtype.kind != "b" or slots.shape != ranks.shape:
        raise ValueError("movable must be boolean and match rankings.")
    context = np.zeros(n, np.int64) if strata is None else np.asarray(strata)
    if context.shape != (n,) or context.dtype.kind not in "iuUSb":
        raise ValueError("Use one integer or string stratum per query.")

    labels = np.bincount(idx, minlength=n)
    keep = labels > 0
    ranks, slots, labels = ranks[keep], slots[keep], labels[keep]
    row = (keep.cumsum() - 1)[idx]
    n = len(labels)
    context_id = np.unique(context[keep], return_inverse=True)[1].ravel()
    _, group, size = np.unique(
        np.column_stack((context_id, slots)),
        axis=0,
        return_inverse=True,
        return_counts=True,
    )
    group = group.ravel()
    peers = size[group]

    ids = np.union1d(ranks, targets)
    width = len(ids)
    if max(len(size) * width * width, n * width) > np.iinfo(np.int64).max:
        raise ValueError("Exchange key range exceeds int64.")
    ranks, targets = np.searchsorted(ids, ranks), np.searchsorted(ids, targets)
    gkey = group[:, None] * width + ranks
    if np.intersect1d(gkey[slots], gkey[~slots]).size:
        raise ValueError("A group cannot move a target held fixed in that group.")
    order = np.lexsort((targets, row))
    row, targets = row[order], targets[order]
    truth = row * width + targets
    if np.any(np.diff(truth) == 0):
        raise ValueError("Duplicate positive pair.")
    matched = np.isin(np.arange(n)[:, None] * width + ranks, truth)
    fixed = matched & ~slots
    denominator = np.minimum(k, labels)
    rank = np.arange(1, k + 1)

    def score(h):
        total = h.sum(1)
        ap = (h * h.cumsum(1) / rank).sum(1) / denominator
        return np.column_stack((ap, total, total / labels))

    observed, constant = score(matched), score(fixed)
    all_partners = _aggregate_contrasts(
        targets,
        row,
        group,
        labels,
        width,
        predictions=ranks,
        slots=slots,
        fixed_hit=fixed,
        denominator=denominator,
    )
    # The grouped total includes each query paired with itself. Subtract
    # that diagonal and divide by the number of remaining partners.
    delta = all_partners - (observed - constant) * peers[:, None]
    expected = observed + delta / np.maximum(peers[:, None] - 1, 1)
    expected[peers == 1] = observed[peers == 1]
    return ExchangeResult(
        n,
        int((~keep).sum()),
        len(size),
        int(((peers > 1) & slots.any(1)).sum()),
        float(observed[:, 0].mean()),
        float(expected[:, 0].mean()),
        int(observed[:, 1].sum()),
        float(expected[:, 1].sum()),
        float(observed[:, 2].mean()),
        float(expected[:, 2].mean()),
    )
