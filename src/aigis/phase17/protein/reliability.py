"""Relative support for ligand retrieval at receptors with no fitted assay rows.

A model fitted on recipient-held-out development predictions can stratify
targets before a molecule is submitted. Its score concerns whether historical
positives are recoverable. It is not a drug activity probability.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def describe_support(views, measured, active):
    """Return features per recipient, using only its edges to training donors.

    All views have shape [recipients,donors] with identical axis order. 'seq'
    and 'esm' are weighted 4-mer and centred ESM cosine similarities. 'pfam'
    marks a shared Pfam family. 'family', 'mf', 'physical' and 'pathway' are
    domain, molecular-function, contact and pathway similarities.
    """
    m = np.asarray(measured, dtype=float)
    a = np.asarray(active, dtype=float)
    if m.ndim != 1 or m.shape != a.shape or not len(m):
        raise ValueError("Use one measurement and active count per donor")
    if not (
        np.isfinite(m).all()
        and np.isfinite(a).all()
        and (m > 0).all()
        and (a >= 0).all()
        and (a <= m).all()
    ):
        raise ValueError("Invalid support counts")
    seq, esm, domain, mf, _contact, _pathway, shared = arrays = tuple(
        np.asarray(views[k], dtype=np.float32)
        for k in ("seq", "esm", "family", "mf", "physical", "pathway", "pfam")
    )
    if any(
        x.ndim != 2
        or x.shape != seq.shape
        or x.shape[1] != len(m)
        or not np.isfinite(x).all()
        for x in arrays
    ):
        raise ValueError("Expected aligned finite recipient by donor views")
    # Characterise both a single strong connection and many weaker ones.
    linked = np.asarray(shared > 0)
    out = {"seq": seq.max(1), "linked": linked.any(1).astype(float)}
    score = 10 * seq + 9 * esm + 4 * domain + 1.75 * mf
    weight = np.exp(score - score.max(1, keepdims=True))
    weight /= weight.sum(1, keepdims=True)
    for key, edge in zip(
        ("seq", "esm", "domain", "mf", "contact", "pathway"), arrays[:6]
    ):
        mx = edge.max(1)
        out[key] = mx
        out[key + "_mean"] = (weight * edge).sum(1)
    out["family_size"] = np.log1p(linked.sum(1))
    out["shared_mass"] = (weight * linked).sum(1)
    out["concentration"] = (weight * weight).sum(1)
    out["strongest"] = score.max(1)
    out["records"] = weight @ np.log1p(m)
    out["positivity"] = weight @ ((a + 0.5) / (m + 1.0))
    out["two_sided"] = weight @ np.log1p(np.minimum(a, m - a))
    return out


def logistic(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -35.0, 35.0)))


@dataclass(frozen=True)
class RecipientSupport:
    """Shared logistic regression and thresholds estimated in training episodes.

    The two global cutoffs stratify all recipients together. The second and
    third pairs of cutoffs stratify unlinked and linked recipients separately.
    A band has its usual interpretation only for comparable donor libraries.
    """

    columns: tuple[str, ...]
    location: np.ndarray
    scale: np.ndarray
    coefficient: np.ndarray
    thresholds: np.ndarray

    @classmethod
    def fit(cls, descriptors, trials, hits, *, columns=None, max_weight=12, ridge=0.03):
        """Fit from historical positive counts and recoveries per pseudo-target.

        Truncate each target's total weight while retaining its empirical hit
        rate. This limits the influence of densely studied targets. A protein
        with no qualifying positives is not treated as an unsuccessful fit.
        """
        keys = tuple(descriptors) if columns is None else tuple(columns)
        n = np.asarray(trials, dtype=float)
        y = np.asarray(hits, dtype=float)
        x = np.column_stack([descriptors[k] for k in keys]).astype(float)
        linked = np.asarray(descriptors["linked"], dtype=bool)
        if (
            n.ndim != 1
            or n.shape != y.shape
            or n.shape != linked.shape
            or n.shape != (len(x),)
            or not np.isfinite(n + y).all()
            or not np.isfinite(x).all()
            or (y < 0).any()
            or (n < y).any()
            or max_weight <= 0
            or ridge <= 0
        ):
            raise ValueError("Invalid pseudo-target outcomes")
        use = n > 0
        if y.sum() <= 0 or (n - y).sum() <= 0:
            raise ValueError("Need recovered and missed positives")
        y = y[use] / n[use]
        x = x[use]
        linked = linked[use]
        w = n[use].clip(max=max_weight)
        w /= w.sum()
        center = w @ x
        scale = np.sqrt(w @ ((x - center) ** 2)).clip(1.0e-6)
        z = np.column_stack([np.ones(len(x)), ((x - center) / scale).clip(-4.0, 4.0)])
        penalty = np.eye(z.shape[1]) * ridge
        penalty[0, 0] = 0.0
        theta = np.zeros(z.shape[1])
        for _ in range(30):
            p = logistic(z @ theta)
            hessian = z.T @ (z * (w * p * (1.0 - p))[:, None]) + penalty
            step = np.linalg.solve(hessian, z.T @ (w * (p - y)) + penalty @ theta)
            theta -= step
            if abs(step).max() < 1.0e-8:
                break
        score = logistic(z @ theta)
        quantile = [1.0 / 3.0, 2.0 / 3.0]
        cuts = np.stack(
            [
                np.quantile(v if len(v) else score, quantile)
                for v in (score, score[~linked], score[linked])
            ]
        )
        return cls(keys, center, scale, theta, cuts)

    def predict(self, descriptors, *, within_group=False):
        x = np.column_stack([descriptors[k] for k in self.columns]).astype(float)
        linked = np.asarray(descriptors["linked"], dtype=bool)
        if not np.isfinite(x).all() or linked.shape != (len(x),):
            raise ValueError("Invalid descriptor matrix")
        z = ((x - self.location) / self.scale).clip(-4.0, 4.0)
        value = logistic(self.coefficient[0] + z @ self.coefficient[1:])
        cutoff = (
            self.thresholds[1 + linked.astype(int)]
            if within_group
            else self.thresholds[0]
        )
        return value, np.sum(value[:, None] > cutoff, axis=1).astype(int)

    def state(self):
        return {
            "columns": np.asarray(self.columns),
            "location": self.location,
            "scale": self.scale,
            "coefficient": self.coefficient,
            "thresholds": self.thresholds,
        }

    @classmethod
    def load(cls, values):
        return cls(
            tuple(map(str, values["columns"])),
            **{
                k: np.asarray(values[k], dtype=float)
                for k in ("location", "scale", "coefficient", "thresholds")
            },
        )
