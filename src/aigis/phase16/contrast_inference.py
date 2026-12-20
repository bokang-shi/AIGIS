"""Implementation of the two-reference response correction.

Training and query kernels follow the same sorted reference ID order.
Pairwise score columns are standardised on source-held rows only.
"""

from dataclasses import dataclass

import numpy as np

from .response_contrast import (
    Scales,
    activity_prior,
    aligned_response,
    relative_response,
    response_model,
)


def train(d_kernel, x_kernel, s_kernel, compound, protein, labels, protein_clusters):
    """Fit three response models with matched source rows.

    d_kernel and x_kernel are the two chemical Gram matrices. s_kernel is
    the adaptive short-window signed-area kernel. Each row of the training
    design needs a molecule, a protein and an observed response label.
    """
    broad = activity_prior(d_kernel, compound, labels)
    focus = activity_prior(x_kernel, compound, labels)
    model = response_model(x_kernel, s_kernel, compound, protein, labels)
    return Contrast(broad, focus, model, s_kernel, np.asarray(protein_clusters))


@dataclass(frozen=True)
class Contrast:
    broad: np.ndarray
    focus: np.ndarray
    model: object
    protein_gram: np.ndarray
    clusters: np.ndarray

    def predict(self, anchor, d, x, s, alignment, prior=None):
        """Return the design for the fitted combiner on new pairs.

        The unmodified base score must be computed on the same rows.
        Optional prior gives one externally trained potency value per row.
        """
        seq = relative_response(self.model, self.protein_gram, x, s, self.clusters)
        local = aligned_response(
            self.model, self.protein_gram, x, s, self.clusters, alignment
        )
        features = [anchor, d @ self.broad, x @ self.focus, seq, local]
        if prior is not None:
            features.append(prior)
        return np.column_stack(features)


@dataclass(frozen=True)
class Blend:
    components: Scales
    chemical: Scales

    @staticmethod
    def fit(source_design):
        """Use complete out-of-fold outputs from the source partition."""
        matrix = np.asarray(source_design)
        if matrix.ndim != 2 or matrix.shape[1] not in (5, 6):
            raise ValueError(
                "Expected five internal columns and optionally one external column"
            )
        components = Scales.from_source(matrix)
        activity = components.apply(matrix)[:, 1:3].mean(1)
        return Blend(components, Scales.from_source(activity))

    def predict(self, design, use_prior=False):
        """Higher scores indicate greater predicted activity."""
        design = np.asarray(design)
        if design.ndim != 2 or design.shape[1] != len(self.components.mean):
            raise ValueError("Training and query designs need the same columns")
        x = self.components.apply(design)
        dose = self.chemical.apply(x[:, 1:3].mean(1))
        main = x[:, 0] + 0.095 * dose + 0.07 * (x[:, 3] + x[:, 4])
        if use_prior:
            if x.shape[1] != 6:
                raise ValueError("No external prior supplied")
            return main + 0.18 * x[:, 5]
        return main
