"""Linear rank correction learned from nested, disjoint donor episodes."""

from __future__ import annotations

import numpy as np

from ..pairs.cold_readout import train


def _channels(cells, exposure_only):
    x = np.asarray(cells, dtype="f")
    if x.ndim != 6 or x.shape[-3:] != (6, 6, 2) or not min(x.shape):
        raise ValueError("Expected rank cell counts from rank_cells")
    if not np.isfinite(x).all() or x.min() < 0:
        raise ValueError("Counts must be finite and nonnegative")

    def expected(a):
        return a[..., :, -1:] * a[..., -1:, :] / np.maximum(1.0e-6, a[..., -1:, -1:])

    active, weak = x[..., 0], x[..., 1]
    n = active + weak
    features = [np.log1p(n), np.log(n + 0.5) - np.log(expected(n) + 0.5)]
    if not exposure_only:
        features.append(np.log(expected(active) + 0.5) - np.log(expected(weak) + 0.5))
    return np.stack(features, axis=-1)


def _design(channels, state):
    if channels.shape[1:] != state["mean"].shape:
        raise ValueError("View counts differ from training")
    z = (
        ((channels - state["mean"]) / state["scale"])
        .clip(-4.0, 4.0)
        .transpose(0, 5, 1, 2, 3, 4)
    )
    pooled = z.mean((2, 3), keepdims=True)
    return np.concatenate(
        (pooled.reshape(len(z), -1), 0.25 * (z - pooled).reshape(len(z), -1)), 1
    ).astype(float)


def fit(
    cells,
    baseline,
    labels,
    ligand,
    protein,
    episode,
    *,
    exposure_only=False,
    penalty=1.0,
):
    """Estimate residual weights using labelled inner episodes from the training source.

    Construct each episode's cells from a reference omitting both its ligand
    and protein clusters. Baseline is the training predictor's scalar offset.
    """
    x = _channels(cells, exposure_only)
    d, t, e = map(np.asarray, (ligand, protein, episode))
    if (
        any(axis.shape != (len(x),) for axis in (d, t, e))
        or e.dtype.kind not in "iu"
        or e.min() < 0
    ):
        raise ValueError("Invalid entity or episode identifiers")
    if len(np.unique(e)) < 2 or e.max() >= len(x):
        raise ValueError("Supply multiple inner episodes numbered from zero")
    if not np.isfinite(penalty) or penalty <= 0:
        raise ValueError("Choose positive finite regularisation")
    state = {
        "mean": x.mean(0),
        "scale": x.std(0).clip(0.15),
        "exposure_only": np.asarray(bool(exposure_only)),
    }
    design = _design(x, state)
    state["coefficient"] = train(
        design,
        np.asarray(baseline),
        np.asarray(labels),
        d,
        t,
        e,
        np.full(design.shape[1], x.shape[-1] * penalty),
    )
    return state


def predict(state, cells):
    """Return an additive shift on the ranking score scale."""
    return (
        _design(_channels(cells, bool(state["exposure_only"])), state)
        @ state["coefficient"]
    )


def reference_contrast(full, partial, support, *, strength=0.8, sharpness=40.0):
    """Extrapolate the score shift away from less informative reference subsets.

    Inputs contain one full shift per pair and one partial shift and mean
    nearest-neighbour similarity per pair by reduced reference set.
    """
    f, x, q = [np.asarray(v, float) for v in (full, partial, support)]
    if x.ndim != 2 or x.shape != q.shape or x.shape[1] < 1 or f.shape != (len(x),):
        raise ValueError("Use full (n,), partial (n,k) and support (n,k)")
    if (
        not all(np.isfinite(item).all() for item in (f, x, q, strength, sharpness))
        or sharpness < 0
    ):
        raise ValueError("Use finite values and nonnegative sharpness")
    w = np.exp(-sharpness * (q - q.min(axis=1, keepdims=True)))
    low = (x * (w / w.sum(axis=1, keepdims=True))).sum(1)
    return f + strength * (f - low)
