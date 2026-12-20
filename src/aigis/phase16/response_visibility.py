"""Response and visibility transfer from a disjoint human receptor panel.

This module implements the calibration and prediction rule for unseen
pairs. It does not read a data set or require a source identifier. All
assignments and assay measurements in the reference panels are supplied
by the caller, separate from observations for the destination evaluation.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.special import expit, logit, softmax

from .adaptive_bridge import Bridge, train_bridge


def _unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1.0e-7)


def protein_affinity(query, bank):
    """Return ESM similarity to the full eligible centring panel.

    query and bank are pairs of arrays from the 150M and 650M encoders.
    Each has shape (proteins, 2, 3, width), ordered by mean/s.d., then
    half/three-quarter/last hidden layer. Only layers 0 and 2 are used.
    Retain the same donor order for both models.
    """
    if len(query) != 2 or len(bank) != 2:
        raise ValueError("Expected two ESM feature banks.")
    affinity = 0.0
    for x, ref in zip(query, bank):
        x, ref = np.asarray(x, "f"), np.asarray(ref, "f")
        if x.ndim != 4 or x.shape[1:3] != (2, 3) or x.shape[1:] != ref.shape[1:]:
            raise ValueError("ESM array shapes differ.")
        value = 0.0
        for i, j, w in [(0, 0, 0.48), (0, 2, 0.18), (1, 0, 0.22), (1, 2, 0.12)]:
            v = _unit(ref[:, i, j])
            centre = v.mean(0)
            value += w * (_unit(_unit(x[:, i, j]) - centre) @ _unit(v - centre).T)
        affinity += 0.5 * value
    return affinity


def sequence_proximity(query_sequences, reference_sequences):
    """Square-root frequency dot products for tripeptides and tetrapeptides."""
    out = np.zeros((len(query_sequences), len(reference_sequences)), dtype="f")

    def profile(sequence, k):
        counts = Counter(sequence[i : i + k] for i in range(len(sequence) - k + 1))
        length = max(1, len(sequence) - k + 1)
        return {symbol: np.sqrt(n / length) for symbol, n in counts.items()}

    for k in (3, 4):
        a = [profile(s, k) for s in query_sequences]
        for j, seq in enumerate(reference_sequences):
            b = profile(seq, k)
            for i, d in enumerate(a):
                out[i, j] += 0.5 * sum(b.get(word, 0.0) * n for word, n in d.items())
    return out


def maxima(query, library, molecule, protein, active, n_receptors, *, batch=2048):
    """Maximum mean-Dice per query, donor receptor and activity channel.

    Fingerprints use five packed 2,048-bit views shaped (rows, 5, 256).
    The molecule, protein and active arrays index the observed records.
    active=0 denotes weak, active=1 denotes active. An unobserved pair
    has no row. A ligand with contradictory measurements can occur in both
    channels. The count matrix distinguishes absent from dissimilar.
    """
    q, ref = np.asarray(query), np.asarray(library)
    if any(x.dtype != np.uint8 or x.shape[1:] != (5, 256) for x in (q, ref)):
        raise ValueError("Expected packed uint8 fingerprints.")
    d, t, y = [np.asarray(a) for a in (molecule, protein, active)]
    if (
        d.ndim != 1
        or d.shape != t.shape
        or d.shape != y.shape
        or not len(d)
        or not np.isin(y, [0, 1]).all()
        or batch < 1
        or d.min() < 0
        or d.max() >= len(ref)
        or t.min() < 0
        or t.max() >= n_receptors
    ):
        raise ValueError("Check the observed record indices and labels.")
    column = (2 * t + y).astype(int)
    count = np.bincount(column, minlength=2 * n_receptors).reshape(n_receptors, 2)
    lookup = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1)
    support = lookup[ref].sum(-1)
    out = np.zeros((len(q), n_receptors * 2), "f")
    for i, one in enumerate(q):
        denom = lookup[one].sum(-1)
        sims = np.empty(len(ref), "f")
        for start in range(0, len(ref), batch):
            rows = slice(start, start + batch)
            num = lookup[one & ref[rows]].sum(-1).astype("f")
            both = np.maximum(support[rows] + denom, 1).astype("f")
            sims[rows] = 0.4 * (num / both).sum(1)
        np.maximum.at(out[i], column, sims[d])
    return out.reshape(len(q), n_receptors, 2), count


@dataclass
class Panel:
    """Rows of query ligand and receiver features on a common donor axis."""

    similarity: np.ndarray  # [query ligands, donor receptors, 2]
    counts: np.ndarray  # [donor receptors, 2]
    receptor: np.ndarray  # [query proteins, donor receptors]
    sequence: np.ndarray  # same index order as receptor

    def evaluate(self, molecule, protein, response):
        y, n, v, k = [
            np.asarray(a)
            for a in (self.similarity, self.counts, self.receptor, self.sequence)
        ]
        if (
            y.ndim != 3
            or y.shape[2] != 2
            or y.shape[1:] != n.shape
            or v.shape != k.shape
            or v.shape[1] != y.shape[1]
            or (n.sum(1) <= 0).any()
        ):
            raise ValueError("Misaligned or empty donor columns.")
        weight = softmax(5 * v, axis=1)
        a, b = y[:, :, 1], y[:, :, 0]
        m = y.max(2)
        sd, mean, peak = m.std(1), m.mean(1), m.max(1)
        chem = np.column_stack(
            [
                peak,
                mean,
                sd,
                (m > 0.32).mean(1),
                (peak - mean) / sd.clip(0.001),
                a.max(1),
                b.max(1),
            ]
        )
        link = np.column_stack(
            [
                v.max(1),
                v.mean(1),
                v.std(1),
                (weight * weight).sum(1),
                weight.max(1),
                k.max(1),
            ]
        )
        if response:
            h = ((a - b) / m.clip(0.02)) * np.all(n > 0, axis=1)
        else:
            h = m**4
        score = np.empty(len(molecule), "f")
        for start in range(0, len(molecule), 512):
            r = slice(start, start + 512)
            score[r] = np.einsum("ij,ij->i", h[molecule[r]], weight[protein[r]])
        if not response:
            score -= h.mean(1)[molecule]
        return score, np.column_stack([chem[molecule], link[protein]])


def design(measured, broad, physical, morgan_load, sequences, molecule, protein):
    """Return two raw scores and the 46 covariates for each candidate pair."""
    molecule, protein = np.asarray(molecule, int), np.asarray(protein, int)
    physical = np.asarray(physical)
    if (
        physical.ndim != 2
        or physical.shape[1] != 14
        or molecule.ndim != 1
        or molecule.shape != protein.shape
        or (molecule < 0).any()
        or (protein < 0).any()
    ):
        raise ValueError(
            "Expected aligned candidate pairs and 14 chemical descriptors."
        )
    r, c = measured.evaluate(molecule, protein, True)
    v, w = broad.evaluate(molecule, protein, False)
    drug = np.column_stack([physical, morgan_load])
    cols = [np.log([len(seq) for seq in sequences])]
    for alphabet in ("LIVAFW", "NQDEST", "KRH", "GP"):
        cols.append([sum(s.count(a) for a in alphabet) / len(s) for s in sequences])
    sequence = np.column_stack(cols)
    return np.column_stack([r, v]), np.column_stack(
        [c, w, drug[molecule], sequence[protein]]
    )


@dataclass
class ConditionalOdds:
    """A candidate-specific change from a jointly learned constant gate."""

    gate: Bridge
    intercept: float
    prior: float
    sensitivity: float
    offset: float
    spread: float
    strength: float

    def delta(self, experts, x):
        s = np.clip(
            (np.asarray(experts) - self.gate.score_mean) / self.gate.score_sd, -5.0, 5.0
        )
        v = np.clip(
            (np.asarray(x) - self.gate.feature_mean) / self.gate.feature_sd, -4.0, 4.0
        )
        coef = self.gate.coefficients
        if (
            v.ndim != 2
            or s.ndim != 2
            or s.shape != (len(v), 2)
            or v.shape[1] != len(coef) - 1
        ):
            raise ValueError("Expected aligned scores and features.")
        evidence = coef[0] + v @ coef[1:] - self.intercept
        p = expit(logit(self.prior) + self.sensitivity * evidence)
        mix = p * s[:, 0] + (1 - p) * s[:, 1]
        return (mix - self.offset) / self.spread, p

    def predict(self, standardised_anchor, experts, x):
        """Add the external correction to an already standardised base score."""
        adjustment, p = self.delta(experts, x)
        anchor = np.asarray(standardised_anchor)
        if adjustment.shape != anchor.shape:
            raise ValueError("The base scores must follow candidate order.")
        return anchor + self.strength * adjustment, p


def fit_odds(
    experts, x, y, compound, receptor, *, prior=0.35, sensitivity=1.4, strength=0.12
):
    """Fit joint and constant response gates using identical outcome labels."""
    if not 0 < prior < 1 or not np.isfinite([prior, sensitivity, strength]).all():
        raise ValueError("Check the prior and transfer parameters.")
    model = train_bridge(experts, x, y, compound, receptor)
    constant = train_bridge(experts, np.empty((len(y), 0)), y, compound, receptor)
    rule = ConditionalOdds(
        model, float(constant.coefficients[0]), prior, sensitivity, 0.0, 1.0, strength
    )
    prediction, _ = rule.delta(experts, x)
    rule.offset = float(prediction.mean())
    rule.spread = max(0.12, float(prediction.std()))
    return rule
