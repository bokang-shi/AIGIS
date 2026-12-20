"""Crossed covariance derivatives with a refit after every change.

For a centred reference inverse H, y responses and Q cross Gram,
the prediction without a constant intercept is Q H y. A perturbation
(K + t A, Q + t B) has derivative B H y - Q H A H y at t=0.
The second term accounts for the change in all fitted donor weights.
"""

import torch


def crossed_action(
    drug_view, protein_views, rows, cols, ref_coefficients, *, distant=None
):
    """Apply ligand by protein product kernels to a column of evidence.

    Views have one row per entity (references first), and one column
    per distinct reference entity. rows and cols align observations,
    with reference observations first. Optional distant weights mix
    reference drugs for the query projection only.
    """
    w = ref_coefficients
    if w.ndim != 2 or drug_view.ndim != 2 or not protein_views:
        raise ValueError("Expected matrices and a list of protein views")
    m, a = drug_view.shape
    if w.size(0) != a or any(
        p.ndim != 2 or p.size(1) != w.size(1) for p in protein_views
    ):
        raise ValueError("Mismatched reference axes")
    u = drug_view @ w
    if distant is not None:
        if distant.shape != (m - a, a):
            raise ValueError("Invalid query projection")
        u = torch.cat((u[:a], u[a:] + distant @ u[:a]), 0)
    if rows.ndim != 1 or rows.shape != cols.shape:
        raise ValueError("Unaligned interaction indices")
    # Avoid a dense Gram matrix over all observed pairs.
    q = u[rows]
    return torch.stack([(q * v[cols]).sum(1) for v in protein_views], dim=1)


def derivative(cross_action, reference_action, apply_projector):
    """Response derivative for one or many covariance perturbations."""
    delta = apply_projector(reference_action)
    if delta.shape != cross_action.shape:
        raise ValueError("Incompatible prediction correction")
    return cross_action - delta
