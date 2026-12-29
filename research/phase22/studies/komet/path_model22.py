"""Graph-only controls and the joint contribution of higher-order paths."""

import numpy as np
import degree_model22 as m

BASE = (
    'chemical',
    'receptor',
    'margins',
    'expected',
    'graph_one',
    'graph_other',
    'graph',
    'null_graph',
    'reports',
    'sampled',
)
WALKS = ('one', 'return', 'nonreturn', 'walk', 'null_walk', 'graph_walk', 'graph_control')
EXTENDED = ('dual', 'dual_walk', 'dual_control', 'dual_probability')
ARMS = BASE + WALKS + EXTENDED
POOLS = ('graph_blend', 'dual_consensus', 'dual_walk_lower', 'dual_probability_lower')
WIDTH = {
    'chemical': 8,
    'receptor': 8,
    'margins': 16,
    'expected': 32,
    'graph_one': 48,
    'graph_other': 48,
    'graph': 96,
    'null_graph': 96,
    'reports': 48,
    'sampled': 48,
    'one': 24,
    'return': 56,
    'nonreturn': 40,
    'walk': 72,
    'null_walk': 72,
    'graph_walk': 168,
    'graph_control': 168,
    'dual': 134,
    'dual_walk': 206,
    'dual_control': 206,
    'dual_probability': 206,
}


def symmetric(x):
    z = x.reshape(len(x), 2, -1)
    return np.column_stack((z.mean(1), abs(z[:, 0] - z[:, 1])))


def direct(g, method):
    # Rows x bank x outcome x group x resolution x statistic.
    col = [0, 1, 3]
    if method == 'expected':
        col = [0]
    if method == 'null_graph':
        col = [0, 2, 4]
    if method == 'reports':
        g = g[:, :, 1:2]
    if method == 'sampled':
        g = g[:, :, :1]
    if method == 'graph_one':
        g = g[:, :, :, :1]
    if method == 'graph_other':
        g = g[:, :, :, 1:2]
    return symmetric(np.take(g, col, axis=-1))


def path(x, method):
    # The direct normalised one-step channel is kept fixed for the two
    # high-order interventions. Only null_walk replaces every path.
    use = {
        'chemical': [0],
        'receptor': [1],
        'margins': [0, 1],
        'one': [2, 3, 4],
        'return': [2, 3, 4, 5, 6, 7, 8],
        'nonreturn': [2, 3, 4, 9, 10],
        'null_walk': [2, 11, 12, 13, 14, 15, 16, 17, 18],
        'graph_control': [2, 3, 4, 13, 14, 15, 16, 17, 18],
        'dual_control': [2, 3, 4, 13, 14, 15, 16, 17, 18],
    }.get(method, list(range(2, 11)))
    return symmetric(np.take(x, use, axis=-1))


def design(method, raw, g, x):
    assert method in ARMS
    if method in ('chemical', 'receptor', 'margins', 'one', 'return', 'nonreturn', 'walk', 'null_walk'):
        result = path(x, method)
    elif method in BASE:
        result = direct(g, method)
    elif method in ('graph_walk', 'graph_control'):
        result = np.column_stack((direct(g, 'graph'), path(x, method)))
    elif method == 'dual':
        result = m.fields(raw, g, 'dual')
    else:
        result = np.column_stack((m.fields(raw, g, 'dual'), path(x, method)))
    assert result.shape == (len(raw), WIDTH[method]) and result.dtype == np.float32
    return result


def mode(method):
    if method == 'dual_probability':
        return 'proper'
    return 'dual' if method in EXTENDED else 'graph'


def pool(delta, method, offset, w, n):
    if method == 'receptor':
        # Equal columns should remain exact ties within one receptor. Use a fixed
        # reduction order, independent of vector alignment or the other queries.
        raw = m.expit(delta.mean(0).reshape(len(w), n))
        out = w[0] * raw[0]
        for k in range(1, len(w)):
            out += w[k] * raw[k]
        return {method: out}
    scores = m.marginalize(delta, mode(method), offset, w, n)
    final = {method: scores[mode(method)]}
    if method in ('dual_walk', 'dual_probability'):
        final[method + '_lower'] = scores[mode(method) + '_lower']
    return final
