"""Set likelihood combined with contrasts between incumbent and outside targets."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import expit

from .challenger import conditional_derivatives
from .exchange_fit import data


@dataclass
class RoleComparison:
    """Precompute the pairs on which an admission decision can be learned.

    Only pairs with opposite historical labels enter the extra likelihood.
    Using labels for retrieval means unobserved and observed, not weak and
    active. The optional directional evidence is a separate input.
    """

    row: np.ndarray
    positive: np.ndarray
    negative: np.ndarray
    weight: np.ndarray
    width: int

    @classmethod
    def build(cls, membership, available, retained, *, cross_only=True):
        y = np.asarray(membership)
        valid = np.asarray(available)
        if (
            y.ndim != 2
            or y.shape != valid.shape
            or valid.dtype != bool
            or not 0 < retained < y.shape[1]
        ):
            raise ValueError("Check reference roster, mask and retained prefix")
        if not np.isin(y, [0, 1]).all():
            raise ValueError("Labels must be binary")
        n, m = y.shape
        i, j = np.triu_indices(m, 1)
        if cross_only:
            keep = (i < retained) & (j >= retained)
            i, j = i[keep], j[keep]
        q, h = np.nonzero(valid[:, i] & valid[:, j] & (y[:, i] != y[:, j]))
        u = i[h]
        v = j[h]
        pos = np.where(y[q, u], u, v)
        neg = np.where(y[q, u], v, u)
        # The diagonal curvature of an equal-score conditional set of size
        # s in M slots sums to s(M-s)/M. A discordant pair contributes 1/2.
        size = valid.sum(1)
        s = (y * valid).sum(1)
        trace = s * (size - s) / np.maximum(1, size)
        frequency = np.bincount(q, minlength=n)
        weight = 2.0 * trace[q] / frequency[q]
        return cls(q, pos, neg, weight, m)

    def derivatives(self, score):
        """Return row losses, gradients and diagonal Hessians."""
        if (
            score.ndim != 2
            or score.shape[1] != self.width
            or self.row.max(initial=-1) >= len(score)
        ):
            raise ValueError("Score grid does not match the reference membership")
        size = score.size
        left = self.row * self.width + self.positive
        right = self.row * self.width + self.negative
        gap = score.ravel()[right] - score.ravel()[left]
        prob = expit(gap)

        def collect(index, values):
            return np.bincount(index, weights=values, minlength=size).reshape(
                score.shape
            )

        g = self.weight * prob
        h = g * (1.0 - prob)
        loss = np.bincount(
            self.row, weights=self.weight * np.logaddexp(0.0, gap), minlength=len(score)
        )
        return (
            loss,
            collect(right, g) - collect(left, g),
            collect(right, h) + collect(left, h),
        )


def fit(
    columns,
    rows,
    membership,
    available,
    retained,
    *,
    contrast=0.5,
    cross_only=True,
    macro=False,
    rounds=80,
    seed=17107,
):
    """Fit one candidate score that is applied without any labels at prediction."""
    import lightgbm as lgb

    if not 0.0 <= contrast <= 1.0 or rounds < 1:
        raise ValueError("Check the mixture and iteration count")
    names = sorted(columns)
    selected = available[rows]
    count = (membership[rows] * selected).sum(1)
    rows = rows[(count > 0) & (count < selected.sum(1))]
    if not len(rows):
        raise ValueError("No informative training rows")
    y = membership[rows]
    mask = available[rows]
    pair = RoleComparison.build(y, mask, retained, cross_only=cross_only)
    if contrast == 1.0 and not len(pair.row):
        raise ValueError("No relevant pairs")
    weight = np.ones((len(y), 1))
    if macro:
        k = mask.sum(1)
        s = (y * mask).sum(1)
        curve = s * (k - s) / k
        weight = (curve.mean() / curve)[:, None]

    def objective(logit, dataset):
        prediction = logit.reshape(y.shape)
        g, h = conditional_derivatives(prediction, y, mask)
        if contrast:
            _, pg, ph = pair.derivatives(prediction)
            g += contrast * (pg - g)
            h += contrast * (ph - h)
        return (g * weight).ravel(), (h * weight).ravel()

    settings = {
        "objective": objective,
        "verbosity": -1,
        "num_leaves": 15,
        "learning_rate": 0.075,
        "max_bin": 63,
        "lambda_l2": 1.0,
        "min_data_in_leaf": 48,
        "num_threads": 1,
        "force_col_wise": True,
        "seed": seed,
        "deterministic": True,
        "metric": "None",
    }
    train = lgb.Dataset(
        data(columns, rows, names),
        label=y.ravel(),
        weight=mask.ravel().astype("f"),
        feature_name=names,
    )
    return lgb.train(settings, train, num_boost_round=rounds)
