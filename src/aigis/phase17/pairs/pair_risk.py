"""Average a squared ranking loss over all opposite-label pairs in each group."""

from __future__ import annotations

import numpy as np


def ranking_gram(z, y, groups):
    """Return the augmented Gram matrix for equal-weight eligible groups.

    If z contains [features, desired response], then taking a quadratic
    form against [coefficient, -1] gives the mean squared error on score
    contrasts. Evaluate every ordered positive-negative pair analytically.
    """
    z, y, groups = map(np.asarray, (z, y, groups))
    if z.ndim != 2 or y.shape != groups.shape or y.shape != (len(z),):
        raise ValueError("Expected aligned 2D predictors, labels and group IDs")
    if set(y.tolist()) != {0, 1}:
        raise ValueError("Expect binary outcomes")
    _, ix = np.unique(groups, return_inverse=True)
    n = int(ix.max() + 1)
    q = y.astype(int) * n + ix
    counts = np.bincount(q, minlength=2 * n).reshape(2, n)
    ok = counts.min(0) > 0
    if not np.any(ok):
        raise ValueError("No eligible matched group")
    weights = ok[ix] / counts.ravel()[q]
    m = np.zeros((2 * n, z.shape[1]))
    # Group sums use one ordered reduction for all feature columns.
    order = q.argsort(kind="stable")
    labels, starts = np.unique(q[order], return_index=True)
    m[labels] = np.add.reduceat(z[order], starts, axis=0) * weights[order][starts, None]
    cross = m[n:].T @ m[:n]
    return (z.T @ (weights[:, None] * z) - cross - cross.T) / ok.sum()


def grouped_loss(z, y, compound, receptor, episode):
    """Construct data and two contrast Gram matrices on training rows only."""

    def assign(ids):
        a = np.column_stack((episode, ids))
        return np.unique(a, axis=0, return_inverse=True)[1].reshape(-1)

    return np.stack(
        (
            z.T @ z / len(z),
            ranking_gram(z, y, assign(compound)),
            ranking_gram(z, y, assign(receptor)),
        )
    )


def coefficients(grams, mixture, ridge):
    """Fit regularised squared errors. The final column is the desired score."""
    if ridge <= 0 or min(mixture) < 0 or not np.isclose(sum(mixture), 1):
        raise ValueError("Choose a convex mixture and positive ridge")
    g = np.einsum("ijk,i->jk", grams, np.asarray(mixture))
    c = g.shape[0] - 1
    return np.linalg.solve(g[:c, :c] + ridge * np.eye(c), g[:c, -1])
