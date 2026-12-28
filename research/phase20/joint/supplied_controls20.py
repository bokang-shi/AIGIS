"""Matched Joint comparisons on an authorized issuer's ranking or dense scores."""
from types import SimpleNamespace
import numpy as np
from scipy.sparse import csr_matrix

import peer_rules20 as rules
import public_messages20 as messages


def links(participating, groups, owners, neighbours):
    """Describe one directed 12-neighbour graph per supplied library.

    Each approved row nominates twelve different other owners from the same
    collection. Rows in an undersized collection must use the individual
    fallback. All excluded rows have their entire contact row set to -1.
    """
    graph = SimpleNamespace(clear=np.asarray(participating), bucket=np.asarray(groups),
                            owner=np.asarray(owners), edge=np.asarray(neighbours))
    messages.validate(graph)
    return graph


def combine(start, axis, graph, weight, *, dense=None, step=96):
    """Mix one molecular prediction with the supplied neighbouring predictions.

    The matrix is already on the common target axis. No conversion from the
    original molecular software, assay data or adjacent library is implicit.
    """
    messages.validate(graph)
    if type(step) is not int or step < 1:
        raise ValueError('Bad batch size')
    eligible, edge = graph.clear, graph.edge
    if weight.shape != edge.shape or len(start) != len(eligible):
        raise ValueError('Unaligned contact information')
    if not np.isfinite(weight).all() or (weight < 0).any() or weight[~eligible].any():
        raise ValueError('Invalid evidence from a speaker')
    n = len(start)
    i, j = np.nonzero(edge >= 0)
    direct = csr_matrix((weight[i, j].astype('f8'), (i, edge[i, j])), shape=(n, n))
    direct.sort_indices()
    code = rules.compact(start, axis)
    if dense is None:
        value = csr_matrix((np.tile(messages.RANK, n),
                            (np.repeat(np.arange(n), 10), code.ravel())), shape=(n, len(axis)))
        value.sort_indices()
    else:
        if dense.shape != (n, len(axis)) or not np.isfinite(dense).all():
            raise ValueError('The dense molecular scores do not match the target axis')
        value = dense
    result = np.empty_like(start)
    for lo in range(0, n, step):
        part = slice(lo, min(n, lo + step))
        a, b = value[part], direct[part] @ value
        if dense is None:
            a, b = a.toarray(), b.toarray()
        result[part] = axis[rules.sorted_ten(a + b, code[part])]
    result[~eligible] = start[~eligible]
    return result


def compare(start, axis, graph, fp, fitted, *, dense=None, threads=1):
    """Return original, equal influence and fitted chemical influence on identical slots."""
    strength = messages.scores({'geometry': fitted}, fp, graph, start, threads=threads)
    equal = (graph.edge >= 0).astype('f4')
    return dict(original=start.copy(),
                equal=combine(start, axis, graph, equal, dense=dense),
                learned=combine(start, axis, graph, strength['geometry'], dense=dense))
