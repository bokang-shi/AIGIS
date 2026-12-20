"""Derive a supplementary measurement prior without dose or activity labels.

Inputs are molecular NystrÃ¶m features and a receptor Gram matrix. The
reference population must exclude the molecules and proteins to be scored.
"""

from __future__ import annotations

import torch

from .product_solver import ProductSystem


@torch.no_grad()
def exposure_model(
    molecule, receptor, d, t, *, strength=20.0, regularisers=(0.0, 0.12), steps=192
):
    """Predict the coverage of the relationship beyond two marginal effects.

    The reference matrix has one row per reported observation. Images of
    unmeasured cells are not filled with zeros. The full receptor and
    ligand landmark axes are fixed ahead of fitting.
    """
    if (
        len(d) != len(t)
        or not len(d)
        or not regularisers
        or strength <= 0
        or steps <= 0
    ):
        raise ValueError("Specify a nonempty reference and positive regularisation")
    y = molecule.new_ones((len(d), 1))
    gram = ((receptor - 1.0) * 1.25).exp()
    result = []
    for offset in regularisers:
        solver = ProductSystem(molecule, gram + offset, d, t)
        alpha, _ = solver.solve(y, y * strength, steps=(steps,))[steps]
        err = (solver.action(alpha) + strength * alpha - y).norm() / y.norm()
        if err > 0.00015 or not torch.isfinite(err):
            raise ArithmeticError(float(err))
        result.append(solver.coefficients(alpha)[:, :, 0])
        del solver
    return {
        "mapping": torch.stack(result).mean(0),
        "centroid": molecule.mean(0),
        "background": gram.mean(0),
    }


def exposure_scores(model, query_molecule, query_receptor, i, j):
    """Query receptor similarities use the same scale as the training Gram."""
    d = query_molecule - model["centroid"]
    t = ((query_receptor - 1.0) * 1.25).exp() - model["background"]
    weight = t @ model["mapping"]
    return (d[i] * weight[j]).sum(1)
