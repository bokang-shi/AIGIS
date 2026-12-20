"""Conditional optimal ordering with a fixed first target.

The first independent candidate maximises hit@1 under the assigned marginals.
Condition on retaining it and maximise the remaining expected AP over the
same nine members. No test-label threshold enters the choice.
"""

from __future__ import annotations

import numpy as np

from .profile_ranking import _states


def keep_first(first, pair):
    a, b = np.asarray(first, dtype="d"), np.asarray(pair, dtype="d")
    n, k = a.shape
    if b.shape != (n, k, k) or k < 2 or np.any(np.diagonal(b, axis1=1, axis2=2) != 0.0):
        raise ValueError("Require at least two targets and zero pair diagonal")
    incidence, layers = _states(k - 1, k - 1)
    # Each remaining target follows the locked first item.
    gain = incidence @ b[:, 1:, 1:] + (a[:, 1:] + b[:, 1:, 0])[:, None, :]
    scores = np.zeros((n, len(incidence)), "d")
    back = np.zeros_like(scores, dtype=np.int32)
    for depth, (groups, items, previous) in enumerate(layers, 2):
        proposal = scores[:, previous] + gain[:, groups[:, None], items] / depth
        which = proposal.argmax(2)
        scores[:, groups] = np.take_along_axis(proposal, which[:, :, None], 2)[:, :, 0]
        back[:, groups] = items[np.arange(len(groups))[None, :], which]
    rows = np.arange(n)
    chosen = np.zeros((n, k), dtype=np.int32)
    mask = np.full(n, len(incidence) - 1, dtype=np.int32)
    for j in reversed(range(1, k)):
        index = back[rows, mask]
        chosen[:, j] = index + 1
        mask ^= 1 << index
    return chosen, a[:, 0] + scores[:, -1]
