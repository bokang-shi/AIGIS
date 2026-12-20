"""Responses relative to a sequence-weighted set of reference proteins."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import softmax

from .joint_response import directional_kernel, fit


def short_kernel(embeddings):
    """Consecutive six-residue means from ESM-2 150M layer 21 states.

    Overlapping windows should already be averaged per residue. Remove
    special tokens and padding before passing one array per protein.
    """
    regions = []
    for x in embeddings:
        if x.ndim != 2 or not len(x):
            raise ValueError("Expected at least one residue state")
        starts = np.arange(0, len(x), 6)
        mean = (
            np.add.reduceat(x, starts, axis=0) / np.diff(np.r_[starts, len(x)])[:, None]
        )
        regions.append(mean.astype(np.float16))
    return directional_kernel(regions, adaptive_weight=1.0)


def neighbour_kernel(training, query, clusters, sharpness=13.0):
    """Difference between a candidate and its nearby source proteins.

    Give each source protein cluster one vote before weighting by
    directional similarity. The cluster labels index the source only.
    """
    kernel = np.asarray(training)
    x = np.asarray(query)
    _, i, count = np.unique(clusters, return_inverse=True, return_counts=True)
    if x.ndim != 2 or x.shape[1] != len(i) or kernel.shape != (len(i), len(i)):
        raise ValueError("Protein kernel dimensions must match the source clusters")
    weights = softmax(sharpness * x - np.log(count[i]), axis=1)
    return x - weights @ kernel


def activity_prior(kernel, compound, response, ridge=4.0, dtype=np.float64):
    """Regress total excess activity per molecule on one molecular kernel."""
    y = np.asarray(response, dtype=dtype)
    _, i = np.unique(compound, return_inverse=True)
    mass = np.bincount(i, weights=y - y.mean()).astype(dtype)
    mass -= mass.mean()
    A = np.array(kernel, dtype=dtype, order="F", copy=True)
    if A.shape != (len(mass), len(mass)):
        raise ValueError("Use the sorted unique training compound catalogue")
    A.flat[:: len(A) + 1] += ridge
    factor = cho_factor(A, overwrite_a=True, check_finite=False)
    v = cho_solve(factor, np.column_stack([np.ones_like(mass), mass]))
    return v[:, 1] - v[:, 0] * (v[:, 1].sum() / v[:, 0].sum())


def response_model(x, s, compound, protein, response, dtype=np.float64):
    """Posterior for responses shrunk toward their compound's measured mean."""
    return fit(
        compound,
        protein,
        response,
        x,
        s,
        shrinkage=1.0,
        drug_correction=1.0,
        protein_correction=0.0,
        nuisance=0.70,
        protein_nuisance=0.0,
        ridge=0.002,
        dtype=dtype,
    )


def relative_response(model, training, compound, protein, clusters, sharpness=13.0):
    """The signed difference is a single evaluation under a shifted kernel."""
    contrast = neighbour_kernel(training, protein, clusters, sharpness)
    return model.predict(compound, contrast) - model.intercept


def aligned_response(model, training, compound, protein, clusters, alignment):
    """Reference proteins are chosen by local alignment instead of trajectory.

    Each alignment is Smith-Waterman BLOSUM62 with gap penalties 10 and 1,
    divided by the geometric mean of both self-alignment scores.
    """
    x = np.asarray(alignment)
    if x.shape != protein.shape:
        raise ValueError("Expected one alignment score per protein and reference")
    _, groups, counts = np.unique(clusters, return_inverse=True, return_counts=True)
    z = (x - x.mean(1, keepdims=True)) / x.std(1, ddof=1, keepdims=True).clip(0.001)
    weights = softmax(1.6 * z - np.log(counts[groups]), axis=1)
    contrast = protein - weights @ training
    strength = 0.21 + np.sqrt(np.clip(1.0 - protein.max(1), 0.0, 1.0))
    return (model.predict(compound, contrast) - model.intercept) / strength


@dataclass(frozen=True)
class Scales:
    mean: np.ndarray
    sd: np.ndarray

    @staticmethod
    def from_source(scores):
        """Use predictions for source examples held out along both axes."""
        scores = np.asarray(scores)
        return Scales(scores.mean(0), scores.std(0).clip(min=1.0e-6))

    def apply(self, scores):
        return (scores - self.mean) / self.sd
