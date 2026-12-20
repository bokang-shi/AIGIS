"""Local response gradients for historical donor publications."""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix


def _matrix(value):
    x = np.asarray(value, dtype=np.float32)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected a finite, nonempty molecular representation matrix.")
    return x


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1.0e-8)


def mixture(graph, observation, response):
    """Join unit molecular, reporting and response vectors along the feature axis."""
    raw = [_unit(_matrix(x)) for x in (graph, observation, response)]
    if len({len(x) for x in raw}) != 1:
        raise ValueError("The three representations must use the same molecules.")
    g, m, y = raw
    return np.column_stack([g * np.sqrt(0.50), m * 0.5, y * 0.5]).astype(np.float32)


class AssayBank:
    """Pool within-study response directions over measured donors.

    Inputs contain one row per distinct historical study, protein, endpoint
    and ligand combination. The ligand vectors have a separate row axis.
    Supply counts, chemistry and labels from the training partition only.
    """

    def __init__(
        self, x, index, protein, paper, endpoint, active, potency, *, seed=1571
    ):
        x = _matrix(x)
        index, protein, paper, endpoint = map(
            np.asarray, (index, protein, paper, endpoint)
        )
        y = np.asarray(active, dtype=np.float32)
        strength = np.asarray(potency, dtype=np.float32)
        identifiers = (index, protein, paper, endpoint)
        if (
            not y.size
            or y.ndim != 1
            or not np.isin(y, [0.0, 1.0]).all()
            or strength.shape != y.shape
            or np.isinf(strength).any()
        ):
            raise ValueError(
                "Use binary responses and finite pX or NaN for censored rows."
            )
        if any(
            i.dtype.kind not in "iu" or i.shape != y.shape or i.min() < 0
            for i in identifiers
        ):
            raise ValueError(
                "Expected one nonnegative integer per recorded observation."
            )
        if index.max() >= len(x) or endpoint.max() > 1:
            raise ValueError("Invalid chemical index or endpoint.")
        n = len(y)
        u = len(np.unique(protein))
        if protein.max() != u - 1:
            raise ValueError("Donor IDs must be dense and start at zero.")
        if paper.max() > (np.iinfo(np.int64).max // u - 1) // 2:
            raise ValueError("Study IDs must fit the combined int64 index.")
        code = (
            paper.astype(np.int64) * 2 + endpoint.astype(np.int64)
        ) * u + protein.astype(np.int64)
        key, group, count = np.unique(code, return_counts=True, return_inverse=True)
        g = group.ravel()
        if np.unique(g * np.int64(len(x)) + index.astype(np.int64)).size != n:
            raise ValueError("Aggregate repeated ligand measurements before fitting.")

        def reduce(weights):
            mat = csr_matrix(
                (weights.astype(np.float32), (g, index)), shape=(len(key), len(x))
            )
            return np.asarray(mat @ x, dtype=np.float32)

        self.centroid = _unit(reduce(np.ones(n, np.float32)))
        donor = key % u
        self.ndonor = u
        exposure = np.sqrt(count).clip(1.0, 8.0).astype(np.float32)
        mass = np.bincount(donor, exposure)
        exposure /= mass[donor]
        self.assay = csr_matrix(
            (exposure, (donor, np.arange(len(key)))), shape=(u, len(key))
        )
        p = np.bincount(g, y)
        overall = (np.bincount(protein, y) + 0.5) / (np.bincount(protein) + 1)
        self.rate = (
            np.log((p + 1.0) / (count - p + 1.0)).clip(-3.0, 3.0).astype(np.float32)
        )
        frequency = np.log(overall / (1.0 - overall))[donor]
        self.deviation = (self.rate - frequency.clip(-3.0, 3.0)).astype(np.float32)

        # Permute response at fixed exposure. Missing quantitative outcomes stay missing.
        rng = np.random.default_rng(seed)
        self.signal = {}
        for kind, values in [("activity", y), ("potency", strength)]:
            finite = np.isfinite(values)
            clipped = np.where(
                finite, values.clip(3.0, 10.0) if kind == "potency" else values, 0.0
            )
            mean = np.bincount(g, clipped) / np.bincount(g, finite).clip(1)
            delta = np.where(finite, clipped - mean[g], 0.0)
            keep = np.flatnonzero(finite)
            order = np.argsort(g[keep])
            permutation = np.arange(n)
            permutation[keep[order]] = keep[
                np.lexsort((rng.random(len(keep)), g[keep]))
            ]
            scale = np.bincount(g, delta**2)
            smooth = np.sqrt(scale / (scale + 1.5))[:, None].astype(np.float32)
            for prefix, weight in [("", delta), ("shuffle_", delta[permutation])]:
                direction = _unit(reduce(weight)) * smooth
                direction[scale < 1.0e-8] = 0.0
                offset = np.sum(direction * self.centroid, axis=1)
                self.signal[prefix + kind] = (direction, offset)
        self.mixed = float(np.mean((p > 0) & (p < count)))
        self.contrast = (
            np.sqrt(np.maximum(p * (count - p) / count, 0.0))
            .astype(np.float32)
            .clip(0.0, 2.0)
        )

    def project(self, query, weights, *, temperature=10.0, controls=True):
        """Return query-by-recipient matrices. Each row of weights mixes donors."""
        q = _matrix(query)
        w = csr_matrix(weights, dtype=np.float32)
        if (
            w.shape[1] != self.ndonor
            or w.shape[0] == 0
            or not np.isfinite(w.data).all()
            or np.any(w.data < 0.0)
            or not np.allclose(w.sum(axis=1), 1.0, atol=1.0e-5)
        ):
            raise ValueError(
                "Each recipient needs a probability distribution over available donors."
            )
        if (
            q.shape[1] != self.centroid.shape[1]
            or not np.isfinite(temperature)
            or temperature < 0
        ):
            raise ValueError("Incompatible query features or invalid temperature.")
        sim = q @ self.centroid.T
        peak = np.exp(temperature * (sim - sim.max(1, keepdims=True)).clip(-1.6, 0.0))

        def assay(value):
            return (self.assay @ value.T).T

        def receive(value):
            return (w @ value.T).T

        # A square root tempers the effect of one locally dominant donor.
        local = np.sqrt(assay(peak).clip(1.0e-8))
        total = receive(local).clip(1.0e-8)

        def dynamic(value):
            return receive(assay(peak * value) / local) / total

        features = {
            "similarity": dynamic(sim),
            "exposure": np.log(total),
            "rate": dynamic(self.rate),
            "deviation": dynamic(self.deviation),
            "heterogeneity": dynamic(self.contrast),
        }
        for name, (direction, offset) in self.signal.items():
            if not controls and name.startswith("shuffle_"):
                continue
            d = q @ direction.T - offset
            features[name] = dynamic(d)
            features[name + "_fixed"] = receive(assay(d))
            features[name + "_size"] = dynamic(np.abs(d))
        return features
