"""Recipient-excluded W ligand transfer and the locked four-column offset policy."""

from __future__ import annotations

import json

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import expit

from ._graph import protein_views
from ._resources import fitted, global_to_shared, shared_axis
from ._retrieval import scan_targets


COLUMNS = ("member_delta", "order_delta", "positive_gate", "weak_gate")
_PROTEIN_KEYS = ("seq", "esm", "family", "mf", "pathway")


def recipient_kernel(gram, reg, power):
    """All leave-one-receptor-out ridge coefficients, with donors on the rows."""
    gram = np.array(gram, dtype=np.float32, copy=True)
    if gram.ndim != 2 or len(gram) != gram.shape[1] or not np.isfinite(gram).all():
        raise ValueError("The protein kernel must be finite and square.")
    np.fill_diagonal(gram, 1.0)
    gram[np.diag_indices(len(gram))] += reg
    precision = cho_solve(
        cho_factor(gram, lower=True, overwrite_a=True, check_finite=False),
        np.eye(len(gram), dtype="f"),
        check_finite=False,
    )
    transfer = -precision / np.diag(precision)[None, :]
    np.fill_diagonal(transfer, 0.0)
    return transfer.clip(0.0) ** power


def _prior(kernel, count):
    mass = count.astype("f") ** 0.62
    if mass.sum() <= 0:
        raise ValueError("An entire W ligand channel has no evidence.")
    p = mass / mass.sum()
    # Diagonal links are zero. Remove the receiver's own probability from the denominator.
    denominator = (1 - p).clip(0.1)
    mean = (p @ kernel) / denominator
    second = (p @ (kernel * kernel)) / denominator
    return mean, np.sqrt((second - mean * mean).clip(1.0e-9))


def _votes(kernel, score, counter, q, receiver, k, slope, power):
    """Top-k plus a spare gives exact re-selection when the receiver was a donor."""
    best = np.argsort(-score, axis=1, kind="stable")[:, : k + 1]
    i = np.arange(len(best))[:, None]
    return _from_prefix(
        kernel, best, score[i, best], counter[i, best], q, receiver, k, slope, power
    )


def _from_prefix(kernel, best, own, opposite, q, receiver, k, slope, power):
    """Reduce a top-(k+1) prefix, including the opposite-class similarity at each donor."""
    use = np.arange(k + 1)
    choices = np.vstack([use[:k]] + [use[use != j] for j in range(k)])
    equal = best[q, :k] == receiver[:, None]
    alternative = np.where(equal.any(1), equal.argmax(1) + 1, 0)
    donors = best[q[:, None], choices[alternative]]
    if np.any(donors == receiver[:, None]):
        raise ValueError("Recipient found in its own donor set.")

    # The final donor defines the floor. Ties there have zero weight.
    similarities = own[:, choices]
    # Flatten first so NumPy accumulates over the same contiguous axis as in training.
    flat = similarities.reshape(-1, k)
    values = np.exp(((flat - flat[:, :1]) * slope).clip(-50.0, 0.0))
    values = np.maximum(values - values[:, -1:], 0.0) ** (-power)
    weights = (values / values.sum(1, keepdims=True).clip(1.0e-20)).reshape(
        similarities.shape
    )
    concentration = np.sum(weights * weights, 2)
    gate = 0.08 + 0.92 * expit((own - opposite - 0.02) / 0.043)
    alt = weights * np.maximum(gate[:, choices], 0.001)
    alt /= alt.sum(2, keepdims=True).clip(1.0e-20)
    links = kernel[donors, receiver[:, None]]
    plain = (links * weights[q, alternative]).sum(1)
    conditional = (links * alt[q, alternative]).sum(1)
    return (
        plain,
        conditional,
        concentration[q, alternative],
        similarities[q, alternative, 0],
    )


def _terms(positive, weak, stats, receiver, direct, count):
    a, c, concentration, peak = positive
    w, n, weak_concentration, _ = weak
    mu, sd, mw, sw = stats
    confidence = (a - mu[receiver]) / (
        np.sqrt(0.02 + concentration) * sd[receiver] + 0.001
    )
    risk = (w - mw[receiver]) / (
        np.sqrt(0.02 + weak_concentration) * sw[receiver] + 0.001
    )
    al, cl, wl, nl = (np.log1p(v / 0.0025) for v in (a, c, w, n))
    x, y = (np.log1p(v.clip(0.0, 20.0)) for v in (confidence, risk))
    poor = expit((0.56 - direct) * 19.0)
    stronger = expit((peak - direct - 0.04) * 20.0)
    scarce = expit((3.7 - np.log1p(count)) * 0.98).astype("f")
    # Preserve float32 arithmetic and operation order of the trained cascade.
    combo = 0.5 * (cl + al) - 0.40 * wl - 0.20 * nl + 0.45 * x - 0.22 * y
    positive_gate = poor * (0.5 * al + 0.5 * cl + 0.45 * x)
    weak_gate = poor * (0.40 * wl + 0.20 * nl + 0.22 * y)
    return dict(
        clear=positive_gate * expit((confidence - 2.0) * 2.0),
        reliable_weak=weak_gate * expit((wl - 1.8) * 3.0),
        strong_leaf=combo * stronger * scarce * expit((al - 1.9) * 3.4),
        sure=combo * poor * expit((peak - 0.65) * 19.0),
        positive_gate=positive_gate,
        weak_gate=weak_gate,
    )


class GatedTransfer:
    """Apply the frozen biological correction on an existing ragged candidate list."""

    def __init__(self, root):
        self.root = root
        self.axis = shared_axis(root)
        self.reverse = global_to_shared(root)
        p = self.policy = json.loads(
            (fitted(root) / "frozen_offsets.json").read_text(encoding="utf-8")
        )
        self.k = int(p["k"])
        if (
            len(p["mix"]) != len(_PROTEIN_KEYS)
            or min(p["mix"]) < 0
            or not np.isclose(sum(p["mix"]), 1.0)
            or p["rank_power"] >= 0
            or self.k < 2
            or self.k >= len(self.axis)
            or set(p["member"]) != {"clear", "reliable_weak", "strong_leaf"}
            or set(p["order"]) != {"sure"}
        ):
            raise ValueError("Incompatible Phase XV transfer policy.")
        views = protein_views(root, self.axis, _PROTEIN_KEYS)
        gram = np.zeros((len(self.axis), len(self.axis)), "f")
        for name, weight in zip(_PROTEIN_KEYS, p["mix"]):
            gram += weight * views[name]
        self.H = recipient_kernel(gram, p["reg"], p["power"])

    def scan(self, five, era="all", *, native=None):
        """Produce complete W matching tensors indexed by sorted shared protein position."""
        return scan_targets(self.root, five, self.axis, "W", era, native=native)

    def _combine(self, cells):
        result = np.zeros((len(cells["positive_gate"]), 4), "f")
        for column, key in enumerate(("member", "order")):
            for name, coeff in self.policy[key].items():
                result[:, column] += cells[name] * np.float32(coeff)
        result[:, 2] = cells["positive_gate"]
        result[:, 3] = cells["weak_gate"]
        return result

    def _rows(self, q, t, n):
        if (
            q.ndim != 1
            or q.shape != t.shape
            or np.any(np.diff(q) < 0)
            or np.any((q < 0) | (q >= n))
        ):
            raise ValueError(
                "Expected sorted, zero-based, local candidate query coordinates."
            )
        if np.any((t < 0) | (t >= len(self.reverse))) or np.any(self.reverse[t] < 0):
            raise ValueError("Recipient outside the shared target catalogue.")
        rows = np.r_[0, np.bincount(q, minlength=n).cumsum()]
        for start in range(0, n, 192):
            scope = slice(start, min(start + 192, n))
            block = slice(rows[scope.start], rows[scope.stop])
            if block.start != block.stop:
                yield scope, block, q[block] - start, self.reverse[t[block]]

    def project_cached(self, q, t, direct, donors):
        """Recalculate scores from the pre-sorted Phase XV development donor archive."""
        if not np.array_equal(donors["t"], self.axis) or direct.shape != q.shape:
            raise ValueError("Incorrect donor or recipient layout.")
        count = donors["count"]
        stats = (*_prior(self.H, count[0]), *_prior(self.H, count[1]))
        n = len(donors["active"])
        prefix = self.k + 1
        result = np.empty((len(q), 4), "f")
        for scope, block, r, target in self._rows(q, t, n):

            def take(name, key, other):
                ids = donors[name][scope, :prefix]
                values = donors[key][scope, :prefix]
                if (
                    ids.shape[1] != prefix
                    or np.any((ids < 0) | (ids >= len(self.axis)))
                    or np.any(np.diff(values[:, :, 0], axis=1) > 0)
                ):
                    raise ValueError("Invalid cached donor prefix.")
                return _from_prefix(
                    self.H,
                    ids,
                    values[:, :, 0],
                    values[:, :, other],
                    r,
                    target,
                    self.k,
                    self.policy["slope"],
                    self.policy["rank_power"],
                )

            cells = _terms(
                take("active", "X", 3),
                take("weak", "Y", 1),
                stats,
                target,
                direct[block],
                count[0, target],
            )
            result[block] = self._combine(cells)
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite cached receptor transfer.")
        return result

    def project(self, q, t, P, N, C):
        """Return [rows,4] float32 offsets in exactly (q,t) order.

        P[n,2117,3] stores mean-Dice maximum, runner-up and Morgan maximum.
        N[n,2117] is the best weak-record mean Dice. C[2,2117] stores counts.
        """
        n, width = len(P), len(self.axis)
        if P.shape != (n, width, 3) or N.shape != (n, width) or C.shape != (2, width):
            raise ValueError(
                "W similarities or support counts have incorrect dimensions."
            )
        if np.any(C < 0) or not all(np.isfinite(x).all() for x in (P, N, C)):
            raise ValueError("Nonfinite W similarities or invalid counts.")
        result = np.zeros((len(t), 4), "f")
        stats = (*_prior(self.H, C[0]), *_prior(self.H, C[1]))
        for scope, block, r, target in self._rows(q, t, n):
            pos, neg = P[scope, :, 0], N[scope]
            args = r, target, self.k, self.policy["slope"], self.policy["rank_power"]
            cells = _terms(
                _votes(self.H, pos, neg, *args),
                _votes(self.H, neg, pos, *args),
                stats,
                target,
                pos[r, target],
                C[0, target],
            )
            result[block] = self._combine(cells)
        if not np.isfinite(result).all():
            raise ValueError("Invalid receptor transfer value.")
        return result


def load_offsets(root, split="dev"):
    """Read the aligned offset archive for replay, with no model fitting or new inference."""
    if split not in ("dev", "public"):
        raise ValueError("Unknown replay split.")
    data = np.load(
        fitted(root) / f"{split}_offsets.npy", allow_pickle=False, mmap_mode="r"
    )
    if data.ndim != 2 or data.shape[1] != len(COLUMNS) or data.dtype != np.float32:
        raise ValueError("The offset archive must have four float32 columns.")
    return data


def apply(member, order, offsets):
    """Add the direct corrections and leave the last two columns for downstream gating."""
    if offsets.shape != (len(member), 4) or order.shape != member.shape:
        raise ValueError("Candidate layout mismatch.")
    return member + offsets[:, 0], order + offsets[:, 1]
