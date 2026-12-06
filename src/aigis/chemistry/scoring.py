"""Project-authored Phase II-C maximum evidence and exact ranking contractions."""
import numpy as np

def maximum_evidence(positions, similarities, associations, protein_count, reference_count):
    maximum = np.zeros(protein_count, dtype=np.float64)
    best_rank = np.full(protein_count, reference_count + 1, dtype=np.int32)
    support = [[] for _ in range(protein_count)]
    for rank, pos in enumerate(positions, 1):
        for column in associations[int(pos)]:
            support[column].append((int(pos), float(similarities[pos])))
            if best_rank[column] > rank:
                best_rank[column] = rank
                maximum[column] = similarities[pos]
    return maximum, best_rank, support

def aggregate_evidence(positions, similarities, associations, protein_count, reference_count,
                       scoring="maximum", normalization="none"):
    """Transfer Phase III positive-support count/sum/mean; preserve old maximum/ID bookkeeping."""
    if scoring not in ("maximum", "id_order", "count", "sum", "mean"):
        raise ValueError("Unsupported chemical aggregation")
    if normalization not in ("none", "divide_by_retrieved") or (
            normalization != "none" and scoring not in ("count", "sum")):
        raise ValueError("Unsupported score normalization for this aggregation")
    maximum, best_rank, support = maximum_evidence(
        positions, similarities, associations, protein_count, reference_count)
    if scoring in ("count", "sum", "mean"):
        support = [[(p, s) for p, s in hits if s > 0] for hits in support]
        best_rank[np.array([not hits for hits in support], dtype=bool)] = reference_count + 1
    counts = np.array([len(hits) for hits in support], dtype=np.int64)
    columns = [c for c, hits in enumerate(support) for _ in hits]
    values = [s for hits in support for _, s in hits]
    sums = np.bincount(columns, weights=values, minlength=protein_count).astype(np.float64)
    means = np.divide(sums, counts, out=np.zeros(protein_count), where=counts > 0)
    if scoring == "count":
        vector = counts.astype(np.float64)
    elif scoring == "sum":
        vector = sums.copy()
    elif scoring == "mean":
        vector = means.copy()
    else:
        vector = maximum.copy()
    if normalization == "divide_by_retrieved":
        vector /= max(len(positions), 1)
    return vector, best_rank, support, counts, maximum, means, sums

def rank_proteins(scores, best_rank, global_indices, chembl_ids, scoring):
    if scoring == "id_order":
        return np.asarray(sorted(np.flatnonzero(scores > 0), key=lambda j: int(chembl_ids[j][6:])), dtype=int)
    order = np.lexsort((global_indices, best_rank, -scores))
    return order[scores[order] > 0]
