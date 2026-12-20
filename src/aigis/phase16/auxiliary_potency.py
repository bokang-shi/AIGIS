"""Quantitative ligand prior learned from a separate, disjoint assay bank.

The caller supplies five packed binary fingerprints, MACCS keys, three
continuous descriptor blocks and an optional previously fitted basis.
There are no target labels or descriptors from the destination in the fit.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

CONTINUOUS = (("physical", 0.09), ("ac", 0.19), ("atom", 0.08))


def kernel(items: Mapping, anchors: Mapping, scaling: Mapping) -> np.ndarray:
    """Compute the compound-to-landmark similarities in one bounded batch."""

    def tanimoto(x, y):
        x = x.astype(np.float32)
        y = y.astype(np.float32)
        cross = x @ y.T
        return cross / np.maximum(x.sum(1)[:, None] + y.sum(1) - cross, 1.0e-4)

    similarity = 0.0
    for view in range(5):
        left = np.unpackbits(items["bits"][:, view], axis=1)
        right = np.unpackbits(anchors["bits"][:, view], axis=1)
        similarity += 0.11 * tanimoto(left, right)
    similarity += 0.09 * tanimoto(items["maccs"], anchors["maccs"])
    for feature, weight in CONTINUOUS:
        mean, scale = scaling[feature]
        x = np.clip((items[feature].astype("f") - mean) / scale, -5.0, 5.0)
        y = np.clip((anchors[feature].astype("f") - mean) / scale, -5.0, 5.0)
        d = 2 * (x @ y.T) - (x * x).sum(1)[:, None] - (y * y).sum(1)
        similarity += weight * np.exp(d / x.shape[1])
    return similarity


def subset(data, rows):
    return {k: data[k][rows] for k in ("bits", "maccs", "physical", "ac", "atom")}


def batches(data, anchors, scaling, root, batch_size):
    n = len(data["bits"])
    result = np.empty((n, root.shape[1]), "f")
    for start in range(0, n, batch_size):
        rows = slice(start, start + batch_size)
        result[rows] = kernel(subset(data, rows), anchors, scaling) @ root
    return result


def normalise(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1.0e-12)


@dataclass(frozen=True)
class Potency:
    anchors: Mapping
    scaling: Mapping
    root: np.ndarray
    centre: np.ndarray
    beta: np.ndarray

    def predict(self, data, batch_size=256):
        x = batches(data, self.anchors, self.scaling, self.root, batch_size)
        return normalise(x - self.centre) @ self.beta


def fit(
    data: Mapping,
    rows: Sequence,
    endpoint: Sequence,
    p_activity: Sequence,
    anchor_rows=None,
    root=None,
    rank=512,
    regulariser=0.13,
    seed=97823,
    batch_size=256,
):
    """Fit the prior. Each record points to the compound at rows[i].

    Only measured quantitative potencies enter. Larger p_activity represents
    stronger measured activity. Centre separately for each measurement type,
    then add the residuals on each ligand before fitting the ridge model.
    """
    n = len(data["bits"])
    if anchor_rows is None:
        anchor_rows = np.random.default_rng(seed).choice(
            n, min(2 * rank, n), replace=False
        )
    anchors = subset(data, anchor_rows)
    scaling = {}
    for feature, _ in CONTINUOUS:
        x = data[feature]
        scaling[feature] = (
            x.mean(0, dtype="d").astype("f"),
            np.maximum(x.std(0, dtype="d").astype("f"), 1.0e-5),
        )
    if root is None:
        k = kernel(anchors, anchors, scaling).astype("d")
        s, u = np.linalg.eigh(k)
        root = (u[:, -rank:] / np.sqrt(np.maximum(s[-rank:], 0.001))).astype("f")
    x = batches(data, anchors, scaling, root, batch_size)
    centre = x.mean(0, dtype="d").astype("f")
    x = normalise(x - centre)
    y = np.clip(np.asarray(p_activity, dtype="d"), 3.0, 11.0)
    endpoint = np.asarray(endpoint)
    for kind in np.unique(endpoint):
        inside = endpoint == kind
        y[inside] -= y[inside].mean()
    sums = np.bincount(np.asarray(rows, dtype="i8"), weights=y, minlength=n)
    gram = x.T @ x
    gram.flat[:: len(gram) + 1] += regulariser * n / x.shape[1]
    beta = np.linalg.solve(gram, x.T @ sums)
    return Potency(anchors, scaling, root, centre, beta)
