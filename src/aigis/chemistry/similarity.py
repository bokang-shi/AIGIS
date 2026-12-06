"""Phase II-C float64 bulk Dice calculation, without score quantization."""
import numpy as np
from rdkit import DataStructs

def dice_similarities(query_fingerprint, reference_fingerprints):
    scores = np.asarray(DataStructs.BulkDiceSimilarity(query_fingerprint, reference_fingerprints), dtype=np.float64)
    if not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any():
        raise ValueError("Invalid similarity scores")
    return scores

def chemical_similarities(query_fingerprint, reference_fingerprints, coefficient="dice"):
    """Phase III binary T=D/(2-D), retaining its float64/empty-vector convention."""
    if coefficient not in ("dice", "tanimoto"):
        raise ValueError("Unsupported similarity coefficient")
    dice = dice_similarities(query_fingerprint, reference_fingerprints)
    return dice if coefficient == "dice" else dice / (2 - dice)
