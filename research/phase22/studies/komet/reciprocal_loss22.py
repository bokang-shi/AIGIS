"""Conditional ranking and upper-tail non-report losses for binary assay retrieval."""

import numpy as np
from scipy.special import expit, logsumexp


def edges(group, y):
    labels, back = np.unique(group, return_inverse=True)
    back = back.ravel()
    order = np.argsort(back, kind='stable')
    cuts = np.flatnonzero(np.diff(back[order])) + 1
    p, n, w = [], [], []
    for q in np.split(order, cuts):
        positive = q[y[q] == 1]
        sampled = q[y[q] == 0]
        if not len(positive) or not len(sampled):
            continue
        pn, nn = len(positive), len(sampled)
        p.append(np.repeat(positive, nn))
        n.append(np.tile(sampled, pn))
        w.append(np.full(pn * nn, 1 / (pn * nn)))
    assert len(p) > 0
    i, j = np.concatenate(p), np.concatenate(n)
    weights = np.concatenate(w) * (0.5 * len(y) / len(p))
    assert abs(weights.sum() - 0.5 * len(y)) < 1e-8
    assert np.all((y[i] == 1) & (y[j] == 0) & (group[i] == group[j]))
    return i, j, weights, len(p)


class Objective:
    def __init__(self, kind, y, t, g):
        self.y = np.asarray(y, 'd')
        assert len(np.unique(self.y)) == 2 and np.isin(self.y, [0, 1]).all()
        self.kind = kind
        self.neg = self.y == 0
        self.count = int(self.neg.sum())
        self.pairs = [edges(axis, self.y) for axis in (t, g)] if kind == 'rank' else []
        assert kind in ('rank', 'tail')
        self.first = None

    def value(self, x):
        losses = np.logaddexp(0, x) - self.y * x
        if self.kind == 'rank':
            order = sum(w @ np.logaddexp(0, x[j] - x[i]) for i, j, w, n in self.pairs)
            return 0.5 * losses.sum() + 0.25 * order
        return losses[~self.neg].sum() + 2 * self.count * (logsumexp(0.5 * losses[self.neg]) - np.log(self.count))

    def gradient(self, x):
        p = expit(x)
        grad = p - self.y
        hess = p * (1 - p)
        if self.kind == 'rank':
            grad *= 0.5
            hess *= 0.5
            for i, j, w, n in self.pairs:
                miss = expit(x[j] - x[i])
                charge = 0.25 * w * miss
                bound = 2 * charge * (1 - miss)
                grad += np.bincount(j, charge, minlength=len(x)) - np.bincount(i, charge, minlength=len(x))
                hess += np.bincount(i, bound, minlength=len(x)) + np.bincount(j, bound, minlength=len(x))
        else:
            u = self.neg
            distribution = 0.5 * np.logaddexp(0, x[u])
            tilt = self.count * np.exp(distribution - logsumexp(distribution))
            assert abs(tilt.sum() - self.count) < 1e-7
            grad[u] *= tilt
            hess[u] = tilt * (hess[u] + 0.5 * p[u] * p[u])
        return grad, np.maximum(hess, 1e-12)

    def __call__(self, scores, data):
        if self.first is None:
            np.testing.assert_array_equal(self.y, data.get_label())
            np.testing.assert_allclose(scores, data.get_init_score(), atol=1e-12, rtol=0)
            self.first = True
        return self.gradient(scores)
