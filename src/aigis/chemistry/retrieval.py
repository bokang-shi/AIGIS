"""Phase II-C stable reference-order ties; exclusions occur before the Top-k cut."""
import numpy as np

def retrieve_ligands(scores, ligand_k, excluded_positions=()):
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError("Expected a finite one-dimensional similarity vector")
    if type(ligand_k) is not int or ligand_k < 1:
        raise ValueError("ligand_k must be positive")
    order = np.argsort(-scores, kind="stable")
    excluded = np.asarray(tuple(excluded_positions), dtype=int)
    if len(excluded):
        if (excluded < 0).any() or (excluded >= len(scores)).any():
            raise ValueError("Exclusion position is outside the reference")
        allowed = np.ones(len(scores), dtype=bool)
        allowed[excluded] = False
        order = order[allowed[order]]
    return order[:ligand_k]
