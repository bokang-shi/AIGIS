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

def rank_proteins(scores, best_rank, global_indices, chembl_ids, scoring):
    if scoring == "id_order":
        return np.asarray(sorted(np.flatnonzero(scores > 0), key=lambda j: int(chembl_ids[j][6:])), dtype=int)
    order = np.lexsort((global_indices, best_rank, -scores))
    return order[scores[order] > 0]
