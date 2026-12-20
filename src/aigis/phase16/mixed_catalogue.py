"""Portable mathematical core for full-catalogue ligand target retrieval.

The routines accept only caller-supplied arrays. None downloads data. Columns of
all score arrays must refer to the same target axis in the same order. A hit
means recorded membership. An unknown entry is not a verified inactive.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Noncompeting:
    """Seven-epoch adaptation of each supervised molecular expert."""

    degree_power: float = 0.61
    inverse_frequency: float = 0.041
    margin: float = 0.58
    reverse_weight: float = 0.08


VIEWS = Noncompeting()
WIDE = Noncompeting(degree_power=0.80, inverse_frequency=0.02)


def target_weights(counts, spec: Noncompeting = VIEWS):
    """Frequency weights normalised by the counts in the fitting bank."""
    x = (counts + 6.0) ** (-spec.inverse_frequency)
    return x / ((x * counts).sum() / counts.sum())


def noncompeting_loss(
    logits, rows, targets, degree, weights, spec: Noncompeting = VIEWS
):
    """Return the training loss for a dense molecule by target logit matrix.

    The sparse rows, targets vectors enumerate unique recorded positives for
    the minibatch. Degree is the per-row number of positives. Each positive
    competes with the log-sum-exp of unknown entries in its row. Other positives
    do not enter that sum. The optional reverse term ranks molecules per target.
    """
    import torch
    from torch.nn.functional import softplus

    positive = logits[rows, targets]
    other = logits.clone()
    other[rows, targets] = -1.0e4
    normalizer = torch.logsumexp(other, 1)
    loss = softplus(normalizer[rows] - positive + spec.margin)
    if spec.reverse_weight:
        loss = loss + spec.reverse_weight * (logits.logsumexp(0)[targets] - positive)
    factor = degree[rows].float() ** (spec.degree_power - 1.0) * weights[targets]
    return (factor * loss).sum() / len(logits)


def reward(observed_degree, catalogue_size: int):
    """Relative reward per recovered target, used for the utility learner's labels.

    Degree is available in the training set only. This is the weighted sum of
    fixed-budget precision, MCC and recall increments, each normalised to one
    for a single-positive molecule.
    """
    d = np.asarray(observed_degree, dtype=np.float32)
    if np.any(d <= 0) or np.any(d >= catalogue_size):
        raise ValueError("Recorded degree must be between 1 and catalogue_size - 1")
    mcc = np.sqrt((catalogue_size - 1.0) / (d * (catalogue_size - d)))
    return 0.36 + 0.39 * mcc + 0.25 / d


def normalize_rows(values):
    x = np.asarray(values)
    return x / np.maximum(x.sum(1, keepdims=True), 1.0e-12)


def catalogue_vote(peak, morgan, broad, soft, hot, fair, morgan_soft, counts):
    """Mix full-library witness strengths on the complete output axis.

    Peak is the best mean Dice over five views. Broad restricts that maximum to
    neighbours with at least five labels. Morgan refers to the radius-2 view
    alone. Soft and hot are sums of Dice powers 8 and 32. Fair sums power 16
    divided by the reference molecule's annotation count. Morgan_soft sums
    power 8 on the radius-2 view. Counts gives per-target ligand support.
    """
    p = np.asarray(counts)[None, :] + 0.5

    def peak_scale(x):
        return x / np.maximum(1.0e-15, x.max(1, keepdims=True))

    return (
        0.28 * peak_scale((peak**18) / p**0.17)
        + 0.20 * peak_scale((fair + hot**0.5) / p**0.43)
        + 0.16 * peak_scale((broad**18) / p**0.29)
        + 0.16 * peak_scale((morgan**12) / p**0.27)
        + 0.11 * peak_scale(soft / p**0.67)
        + 0.09 * peak_scale(morgan_soft / p**0.63)
    )


def full_pool(neural: Mapping, votes: Mapping, catalogue, graph=None, language=None):
    """Combine retrieval and molecular evidence before taking the best 64.

    Molecular maps contain normalised predictions on one common axis, after
    truncating each expert to its 256 highest supported targets. Catalogue must
    have undergone its own top-256 truncation. Graph and language are optional
    pairs of already normalised molecular-embedding neighbour estimates.
    """
    a = neural
    norm = normalize_rows
    parent = 0.5 * a["base"] + 0.5 * a["refwide"]
    second = 0.5 * a["set"] + 0.5 * a["wide"]
    core = (
        0.18 * norm(votes["joint_core"])
        + 0.19 * norm(votes["joint_hot"])
        + 0.22 * norm(votes["joint_first"])
        + 0.19 * norm(votes["morgan_core"])
        + 0.12 * norm(votes["joint_all"])
        + 0.1 * norm(votes["joint_peak"] ** 15)
    )
    dense = (
        0.28 * norm(votes["many_core"])
        + 0.28 * norm(votes["many_hot"])
        + 0.24 * norm(votes["many_all"])
        + 0.2 * norm(votes["many_peak"] ** 16)
    )
    sparse = (
        0.50 * norm(votes["rare_core"])
        + 0.25 * norm(votes["joint_tail"])
        + 0.25 * norm(votes["rare_peak"] ** 16)
    )
    p = 0.255 * parent + 0.28 * second + 0.35 * core + 0.072 * dense + 0.043 * sparse
    p = 0.86 * p + 0.14 * norm(catalogue)
    if (graph is None) != (language is None):
        raise ValueError("Provide both encoder estimates or neither")
    if graph is not None:
        p = 0.81 * p + 0.115 * graph + 0.075 * language
    return p


def shortlist(scores, k: int = 64):
    """Nominate the k largest entries, then put them in descending order."""
    if not (0 < k <= scores.shape[1]):
        raise ValueError("k is outside the target axis")
    idx = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    row = np.arange(len(idx))[:, None]
    return idx[row, np.argsort(-scores[row, idx], axis=1, kind="stable")]


def normalize_expert(score):
    """Use the spread of the 14 best proposals as a common per-query scale."""
    strongest = np.sort(score, axis=1)[:, -14:]
    return (score - strongest[:, -1:]) / np.maximum(
        strongest.std(1, keepdims=True), 0.125
    )


def combine(scores: Sequence, weights: Sequence[float]):
    """Make a convex combination of evidence on the same proposal set."""
    if len(scores) != len(weights) or not len(scores):
        raise ValueError("Provide one coefficient per expert")
    if min(weights) < 0 or not np.isclose(sum(weights), 1.0):
        raise ValueError("Expected non-negative weights summing to one")
    dest = np.zeros_like(scores[0])
    for score, weight in zip(scores, weights):
        if score.shape != dest.shape or not np.isfinite(score).all():
            raise ValueError("Score arrays must be finite and aligned")
        dest += float(weight) * normalize_expert(score)
    return dest


def choose(target_ids, membership, presentation):
    """Admit exactly ten distinct candidates, then rank only these ten."""
    if membership.shape != presentation.shape or target_ids.shape != membership.shape:
        raise ValueError("Use identically shaped query-by-candidate matrices")
    if target_ids.ndim != 2 or target_ids.shape[1] < 10:
        raise ValueError("At least ten candidates are required")
    ordered = np.sort(target_ids, axis=1)
    if np.any(ordered[:, 1:] == ordered[:, :-1]):
        raise ValueError("Candidates must be unique within each query")
    if not np.isfinite(membership).all() or not np.isfinite(presentation).all():
        raise ValueError("Candidate scores must be finite")
    members = np.argpartition(-membership, 9, axis=1)[:, :10]
    row = np.arange(len(members))[:, None]
    rank = np.argsort(-presentation[row, members], axis=1, kind="stable")
    return target_ids[row, members[row, rank]]


def profile_balance(probability, fraction: float):
    """Adjust a held-out multi-label classifier to equal prior odds.

    The probability estimates that the query has five or more annotations.
    Fraction is the share of such queries in the *training population*. No
    label or empirical prevalence from the prediction population is used.
    """
    if not 0.0 < fraction < 1.0:
        raise ValueError("Both sparse and dense labels are required")
    estimate = np.asarray(probability)
    adjusted = estimate * (1.0 - fraction)
    return (adjusted / (adjusted + (1.0 - estimate) * fraction)).clip(0.001, 0.999)


def rank_catalogue(
    target_ids,
    count_scores,
    utility_scores,
    pair_scores,
    conditional_scores=None,
    probability=None,
    fraction=None,
):
    """Score one candidate pool using three learners and an optional fourth.

    The three models are a binary record classifier, a classifier with
    fractional training rewards, and a LambdaRank learner. Pass raw margins.
    The optional record learner also sees conditional and series-based
    evidence. Its contribution to membership is twice its ordering weight.
    """
    arrays = [count_scores, utility_scores, pair_scores]
    admission = combine(arrays, [0.50, 0.20, 0.30])
    presentation = combine(arrays, [0.20, 0.50, 0.30])
    if conditional_scores is not None:
        if probability is None or fraction is None:
            raise ValueError("A profile estimate and training prevalence are required")
        p = profile_balance(probability, fraction)
        if p.shape != (len(admission),):
            raise ValueError("Expected one profile probability per query")
        r = 0.70 * (0.5 + 0.5 * p[:, None])
        z = normalize_expert(conditional_scores)
        admission = (1.0 - r) * admission + r * z
        presentation = (1.0 - 0.5 * r) * presentation + 0.5 * r * z
    return choose(target_ids, admission, presentation)


def partial_edges(records, panel=False, donor_count=896, ridge=0.25):
    """Regress target co-recording on a frequent-donor panel with diagonal removed.

    Records is a SciPy CSR matrix of fitting molecules by targets, with one
    per recorded positive. The panel variant reduces the weight of sparse rows.
    Returns a target-to-donor index, partial and directional regression maps,
    and the corresponding unconditioned marginal association. Last row is a
    null donor for targets outside the frequent set.
    """
    from scipy.linalg import cho_factor, cho_solve
    from scipy.sparse import diags

    count = np.asarray(records.sum(0)).ravel()
    degree = np.diff(records.indptr).astype("f")
    if not len(degree) or np.any(degree < 1):
        raise ValueError("Only labelled reference rows can enter this map")
    if donor_count < 1 or ridge <= 0.0:
        raise ValueError("Use a positive number of donors and ridge coefficient")
    weight = degree ** (-0.38 if panel else -0.68)
    if panel:
        weight *= np.where(degree >= 5, 1.0, 0.075)
    n = min(donor_count, len(count))
    selected = np.argsort(-count, kind="stable")[:n]
    lookup = np.full(len(count), n, dtype="i4")
    lookup[selected] = np.arange(n)
    g = (records[:, selected].T @ (diags(weight) @ records)).toarray()
    sizes = np.sqrt(np.asarray(records.T @ weight).ravel() + 1.0)
    g /= sizes[selected, None]
    g /= sizes[None, :]
    a = g[:, selected].copy(order="F")
    a[np.diag_indices(n)] += ridge
    inverse = cho_solve(cho_factor(a, overwrite_a=True), np.eye(n, dtype="f"))
    beta = inverse @ g
    beta[:, selected] = -inverse / np.diag(inverse)[None, :]
    beta[np.arange(n), selected] = g[np.arange(n), selected] = 0.0
    scale = sizes[None, :] / sizes[selected, None]
    return (
        lookup,
        np.pad(beta, ((0, 1), (0, 0))),
        np.pad(beta * scale, ((0, 1), (0, 0))),
        np.pad(g * scale, ((0, 1), (0, 0))),
    )
