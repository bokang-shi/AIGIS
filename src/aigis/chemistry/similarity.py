"""Phase II-C float64 bulk Dice calculation, without score quantization."""
import numpy as np
from rdkit import DataStructs

def dice_similarities(query_fingerprint, reference_fingerprints):
    scores = np.asarray(DataStructs.BulkDiceSimilarity(query_fingerprint, reference_fingerprints), dtype=np.float64)
    if not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any():
        raise ValueError("Invalid similarity scores")
    return scores
