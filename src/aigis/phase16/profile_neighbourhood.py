"""Choose a local-evidence regime using training-only neighbourhood statistics.

All experts see the ordinary, unfiltered donor search at prediction time.
The second and third experts saw simulated low-local-evidence conditions
during training. Their prior weights depend only on similarities to known
donors. A removed reference still contributes to the global summary. This
is an intervention on local evidence, not exclusion from the whole model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import softmax


def describe(sim):
    x = np.asarray(sim, dtype="d")
    if x.ndim != 2 or x.shape[1] != 144 or not np.isfinite(x).all():
        raise ValueError("Use ordered 96+48 donor similarities.")
    return np.stack([x[:, 0], x[:, :8].mean(1), x[:, 95], x[:, 96]], axis=1)


@dataclass
class Regimes:
    centers: np.ndarray
    precisions: np.ndarray
    normalizers: np.ndarray

    @classmethod
    def fit(cls, training, *, noise=0.04):
        centers = []
        precisions = []
        normalizers = []
        if noise <= 0.0:
            raise ValueError("Each domain requires a positive noise floor.")
        for sims in training:
            x = describe(sims)
            if len(x) < 2:
                raise ValueError("Insufficient training rows.")
            covariance = np.cov(x.T) + noise**2 * np.eye(x.shape[1])
            centers.append(x.mean(0))
            precisions.append(np.linalg.inv(covariance))
            normalizers.append(np.linalg.slogdet(covariance)[1])
        return cls(np.array(centers), np.array(precisions), np.array(normalizers))

    def weights(self, similarity):
        dev = describe(similarity)[:, None, :] - self.centers[None]
        distance = np.einsum("nbi,bij,nbj->nb", dev, self.precisions, dev)
        return softmax(-0.5 * (distance + self.normalizers), axis=1)

    def mix(self, similarity, predictions):
        p = np.asarray(predictions, "d")
        w = self.weights(similarity)
        if p.ndim != 3 or p.shape[:2] != w.shape or not np.all((p >= 0.0) & (p <= 1.0)):
            raise ValueError("Supply query by expert by candidate probabilities.")
        return np.einsum("nbk,nb->nk", p, w)
