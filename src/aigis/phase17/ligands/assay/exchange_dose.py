"""Historical response features for both incumbent and outside candidates."""

from __future__ import annotations

import numpy as np


def dose_features(geometry, spread, exposure, direct, ordinal):
    """Separate assay opportunity features and directional dose features.

    geometry contains mean-similarity maxima, eighth and twenty-fourth powers
    for observation, window, floor-free, active, weak and four potency levels.
    spread is the across-view dispersion of observed, active and weak maxima.
    exposure, direct and ordinal are out-of-sample donor predictions.
    """
    a = np.asarray(geometry, float)
    if a.ndim != 4 or a.shape[2:] != (9, 3) or spread.shape != a.shape[:2] + (3,):
        raise ValueError("Check the aligned dose and dispersion fields")
    if any(t.shape != a.shape[:2] for t in (exposure, direct, ordinal)):
        raise ValueError("Check the score widths")
    if (
        any(not np.isfinite(u).all() for u in (a, spread, exposure, direct, ordinal))
        or a.min() < 0
        or a[:, :, 0, 0].max() > 1.000001
    ):
        raise ValueError("Invalid dose inputs")
    p = a[:, :, :, 0]
    eighth = np.log1p(a[:, :, :, 1] / (0.7**8))
    strong = np.log1p(a[:, :, :, 2] / (0.7**24))
    evidence = a[:, :, 0, 1] / (a[:, :, 0, 1] + 0.6**8)
    baseline = {
        "opportunity": evidence,
        "maximum": p[:, :, 0],
        "observed_mass": eighth[:, :, 0],
        "observed_sharp": strong[:, :, 0],
        "observed_spread": spread[:, :, 0],
        "observed_projection": evidence * exposure,
    }
    signed = {
        "contrast_peak": p[:, :, 3] - p[:, :, 4],
        "contrast_mass": eighth[:, :, 3] - eighth[:, :, 4],
        "contrast_sharp": strong[:, :, 3] - strong[:, :, 4],
        "contrast_spread": spread[:, :, 1] - spread[:, :, 2],
        "contrast_window": p[:, :, 5] - p[:, :, 8],
        "contrast_narrow": eighth[:, :, 6] - eighth[:, :, 8],
        "contrast_direct": evidence * (direct - exposure),
        "contrast_thresholds": evidence * (ordinal - exposure),
        "contrast_resolution": evidence * (ordinal - direct),
    }

    def cast(block):
        return {"evidence_" + key: value.astype("f") for key, value in block.items()}

    return cast(baseline), cast(signed)
