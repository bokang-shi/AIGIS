"""Estimate target-specific evidence in excess of neighbouring chemical predictions."""

import numpy as np
from scipy.special import softmax

from .diffusion import _link, _support, _values


class Background:
    """Compare assay-linked transport with two chemical neighbourhoods.

    All four fields are probabilities predicted on the supplied query structures.
    There are no compound annotations, outcomes, or reference labels on the graph.
    """

    def __init__(self, graph):
        adj, similarity = graph

        def operator(beta):
            logits = np.where(adj >= 0, beta * similarity, -1.0e4)
            return _link(adj, softmax(logits, 1))

        self.sharp = operator(11.0)
        self.diffuse = operator(2.0)

    def terms(self, exchange, sl, ids):
        sources = exchange.scores + exchange.marginals

        def aggregate(operator):
            return np.stack(
                [_values(operator[sl], scores, ids) for scores in sources], axis=-1
            )

        long = exchange.long[sl]
        trust = exchange.trust[sl, None, None] * exchange.support[sl, None, None]
        reliability = np.minimum(1.0, _support(long)[:, None, None] / 2.7) ** 0.4
        scale = reliability * trust * (0.55 + 0.45 * exchange.coverage[sl, None, None])

        def f(x):
            return np.log1p(exchange.mass * x)

        peers = f(0.60 * aggregate(exchange.long) + 0.40 * aggregate(exchange.direct))
        local = f(aggregate(self.sharp))
        context = f(aggregate(self.diffuse))
        delta = peers - context
        # Compare predicted activity and weak evidence against the wider neighbourhood.
        response = scale * (delta[:, :, 2:3] - delta[:, :, 3:4])
        close = scale * (peers[:, :, :2] - local[:, :, :2])
        mixed = scale * (
            peers[:, :, :2] - 0.65 * context[:, :, :2] - 0.35 * local[:, :, :2]
        )
        return close, mixed, response

    def corrections(self, exchange, sl, ids):
        close, mixed, response = self.terms(exchange, sl, ids)
        return 6.0 * close + 3.0 * response, 6.0 * mixed + 2.0 * response
