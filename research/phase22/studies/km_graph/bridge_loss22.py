"""Balanced within-entity logistic loss and a diagonal majorizer."""

import numpy as np
from scipy.special import expit

SETTINGS = {
    'binary': (1.0, 0.0, 0.0),
    'balanced': (0.4, 0.3, 0.3),
    'drug': (0.25, 0.70, 0.05),
    'protein': (0.25, 0.05, 0.70),
}


def contrasts(y, key):
    idx = np.argsort(key, kind='stable')
    groups = np.split(idx, np.flatnonzero(np.diff(key[idx])) + 1)
    entries = []
    for rows in groups:
        high = rows[y[rows] == 1]
        low = rows[y[rows] == 0]
        if len(high) > 0 and len(low) > 0:
            n = len(high) * len(low)
            entries.append((np.repeat(high, len(low)), np.tile(low, len(high)), np.full(n, 1 / n)))
    assert entries
    i, j, w = [np.concatenate(items) for items in zip(*entries, strict=True)]
    assert np.all(y[i] == 1) and np.all(y[j] == 0) and np.array_equal(key[i], key[j])
    w *= len(y) / len(entries)
    assert abs(w.sum() - len(y)) < 1e-8
    return i, j, w, len(entries)


class Loss:
    def __init__(self, y, drug, target):
        self.y = y.astype('d')
        self.sets = [contrasts(y, d) for d in (drug, target)]
        self.counts = [dict(mixed=n, pairs=len(i)) for i, j, w, n in self.sets]

    def evaluate(self, score, objective):
        a, b, d = SETTINGS[objective]
        signs = 1 - 2 * self.y
        loss = a * np.logaddexp(0, score * signs).sum()
        for (i, j, w, _), weight in zip(self.sets, (b, d), strict=True):
            loss += weight * (w @ np.logaddexp(0, score[j] - score[i]))
        return loss

    def objective(self, policy):
        a, b, d = SETTINGS[policy]

        def derivatives(score, dataset):
            n = len(score)
            p = expit(score)
            grad = a * (p - self.y)
            curvature = a * p * (1 - p)
            for (i, j, w, _), weight in zip(self.sets, (b, d), strict=True):
                if weight == 0:
                    continue
                rate = expit(score[j] - score[i])
                g = w * weight * rate
                h = 2 * g * (1 - rate)
                grad += np.bincount(j, weights=g, minlength=n) - np.bincount(i, weights=g, minlength=n)
                curvature += np.bincount(j, weights=h, minlength=n) + np.bincount(i, weights=h, minlength=n)
            return grad, np.maximum(curvature, 1e-9)

        return derivatives
