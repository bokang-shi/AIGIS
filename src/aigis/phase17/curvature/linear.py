"""Switch between two calibrations of the same conditional linear score."""

from __future__ import annotations

import numpy as np

from .routing import Scores


def linear_switch(scores: Scores) -> np.ndarray:
    """Re-use the columns of a fitted response model, including matched controls.

    The raw alternative uses the sensitivity of the projected linear fit.
    The empirical alternative measures the deviation of each assignment
    from the distribution of assignments on that same query. This function
    transfers no information between query rows.
    """
    response = np.asarray(scores.uniform)
    if response.ndim != 2 or response.shape[1] < 2:
        raise ValueError("Supply the observed score and matched controls")
    centre = response.mean(axis=1, keepdims=True)
    spread = response.std(axis=1, keepdims=True)
    empirical = (response - centre) / (spread + 0.1)
    local = response + scores.joint_gate[:, None] * (empirical - response)
    g = scores.protein_gate[:, None]
    return (1.0 - g) * local + 3.0 * g * scores.unconstrained
