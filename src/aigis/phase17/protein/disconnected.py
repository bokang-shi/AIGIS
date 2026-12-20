"""Detect excess family gaps using fixed, biologically assigned memberships.

This does not use the truth status of any candidate.  Each unobserved protein
has an observed number of other proteins sharing a domain. Under uniform
assignment of the same number of pharmacological donors without replacement,
its probability of being disconnected is a simple ratio of combinations.
"""

from __future__ import annotations

import numpy as np


def disconnected_fraction(group, family_size, *, measure="links"):
    """Return excess fraction, observed unlinked mass, expected unlinked mass.

    Group codes 0, 1, 2 denote no family link, no record with a link, and
    an observed donor. Input family_size includes the protein itself when
    a family assignment exists. No supplied family is represented by 0.

    In the default comparison every unobserved protein is weighted by its
    number of potential neighbours. Use measure='proteins' for equal weight.
    This is an allocation diagnostic, not a probability of activity.
    """
    g, b = np.asarray(group), np.asarray(family_size)
    n = len(g)
    if (
        not n
        or g.ndim != 1
        or b.shape != g.shape
        or not np.isin(g, (0, 1, 2)).all()
        or not np.issubdtype(b.dtype, np.integer)
        or np.any((b < 0) | (b > n))
        or measure not in ("links", "proteins")
    ):
        raise ValueError("Expected group codes and inclusive domain-neighbour counts")
    eligible = g != 2
    k = eligible.sum()
    if k == 0:
        return 0.0, 0.0, 0.0
    degree = np.maximum(0, b.astype(np.int64) - 1)
    amount = degree if measure == "links" else np.ones_like(degree)
    expected_if = np.zeros(n, dtype=float)
    expected_if[0] = 1.0
    i = np.arange(1, k)
    expected_if[1:k] = np.cumprod((k - i) / (n - i))
    expected = float((expected_if[degree[eligible]] * amount[eligible]).sum())
    observed = float(amount[g == 0].sum())
    return max(0.0, 1.0 - expected / observed) if observed else 0.0, observed, expected
