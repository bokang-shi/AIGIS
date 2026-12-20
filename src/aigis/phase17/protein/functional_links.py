"""Donor-only similarity for unannotated-by-assay proteins.

A term's reliability and inverse frequency are frozen on the donor set. External
recipients cannot change the feature space or any other recipient's score.
"""

import numpy as np
from scipy.sparse import csr_matrix


def term_coverage(row, term, size, vocabulary, parent=None, *, propagation=0.0):
    """Binary direct memberships and strongest attenuated ancestor membership.

    parent contains non-negative (child, parent) column indices in one
    vocabulary. Use is-a edges only unless the corresponding relation has
    the required annotation-propagation semantics.
    """
    row, term = np.asarray(row, int), np.asarray(term, int)
    if row.ndim != 1 or row.shape != term.shape or not 0.0 <= propagation <= 1.0:
        raise ValueError("Expected parallel nonnegative memberships")
    initial = csr_matrix(
        (np.ones(len(row), "f"), (row, term)), shape=(size, vocabulary)
    )
    initial.data[:] = 1.0
    if parent is None or not propagation:
        return initial
    edges = np.asarray(parent, int)
    graph = csr_matrix(
        (np.ones(len(edges), "f"), (edges[:, 0], edges[:, 1])),
        shape=(vocabulary, vocabulary),
    )
    graph.data[:] = 1.0
    out, score = initial, initial
    for depth in range(1, 41):
        propagated = out @ graph
        # This sparse multiplication counts incoming paths. Only the
        # shortest path matters when attenuating a parent's occurrence.
        propagated.data[:] = 1.0
        new = initial.maximum(propagated)
        if new.nnz == out.nnz:
            return score
        score = score.maximum(propagated.multiply(np.float32(propagation**depth)))
        out = new
    raise ValueError("Unexpected ontology depth")


def unit_rows(features):
    x = csr_matrix(features, dtype=np.float32)
    scale = np.asarray(x.multiply(x).sum(1)).ravel()
    return x.multiply((1.0 / np.maximum(np.sqrt(scale), 1.0e-8))[:, None]).tocsr()


def donor_links(reference, recipients, *, exponent=0.5, smooth=2.0):
    """Return cosine similarity based only on reference-supported features."""
    ref, other = (csr_matrix(v, dtype=np.float32) for v in (reference, recipients))
    if ref.shape[1] != other.shape[1] or not ref.shape[0] or smooth <= 0.0:
        raise ValueError("Align both matrices to a common term dictionary")
    count = ref.getnnz(0)
    gain = np.log((ref.shape[0] + smooth) / (count + smooth)) ** exponent
    gain = (gain * (count > 0)).astype("f")
    a = unit_rows(ref.multiply(gain[None, :]))
    b = unit_rows(other.multiply(gain[None, :]))
    return (b @ a.T).toarray()
