"""CPU replay of shared molecular encoders and precomputed receptor projections.

This module needs NumPy and arrays supplied by a caller. The scoring code does
not depend on any particular catalogue, assay cohort or query bundle.
"""

from __future__ import annotations

import numpy as np


def unit(z):
    return z / np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1.0e-8)


def encode(x, w, prefix):
    def a(k):
        return w[prefix + k]

    g = (x - a("mean")) / a("sd")
    for sl, s in [(slice(0, 256), 16.0), (slice(256, None), 11.3137)]:
        g[:, sl] = s * unit(g[:, sl]) * np.any(x[:, sl] != 0, axis=1)[:, None]
    z = g @ a("w_in").T + a("bias_in")
    z -= z.mean(1, keepdims=True)
    z /= np.sqrt(np.mean(z * z, axis=1, keepdims=True) + 1.0e-5)
    z = z * a("norm") + a("bias")
    z = z / (1.0 + np.exp(-z.clip(-80.0, 80.0)))
    z = unit((z @ a("w_out").T).reshape(len(x), 2, -1))
    return z * a("scale")[None, :, None]


def dose_code(x, w):
    g = []
    for key, s, t in [
        ("graph", slice(0, 256), 0.6),
        ("language", slice(256, None), 0.4),
    ]:
        raw = x[:, s]
        mean = w[key + "_mean"]
        sd = w[key + "_std"]
        z = unit((raw - mean) / np.maximum(sd, 0.08 * sd.mean()))
        g.append((z * np.sqrt(t) * np.any(raw != 0, axis=1)[:, None]).astype("f"))
    return np.column_stack([*g, np.full(len(x), float(w["dose_bias"]), "f")])


class InductiveReadout:
    """Score molecules and proteins using a saved projection bundle.

    Each receptor column is computed with the same trained function. Where
    available, historical donors provide their own measured-state codes.
    """

    def __init__(self, arrays):
        self.w = arrays
        self.n_targets = len(arrays["n_obs"])
        self.donors = arrays["donors"]
        self.group = arrays["group"]
        self.counts = arrays["n_obs"]
        self.fields = tuple(arrays["fields"].astype(str).tolist())

    def predict(self, features, t=None, keys=None, paired=False):
        x = np.asarray(features, "f")
        if x.ndim != 2 or x.shape[1] != 384 or not len(x) or not np.isfinite(x).all():
            raise ValueError(
                "Expected a non-empty matrix of molecular vectors with 384 dimensions"
            )
        if t is None:
            if paired:
                raise ValueError("A target index is required for every query")
            col = slice(None)
        else:
            col = np.atleast_1d(np.asarray(t))
            if (
                col.ndim != 1
                or not np.issubdtype(col.dtype, np.integer)
                or (paired and len(col) != len(x))
                or np.any(col < 0)
                or np.any(col >= self.n_targets)
            ):
                raise ValueError("Incompatible target indices")
        requested = (
            self.fields
            if keys is None
            else (keys,)
            if isinstance(keys, str)
            else tuple(keys)
        )
        for k in requested:
            if k not in self.fields:
                raise KeyError(k)
        w = self.w
        cache = {}

        def product(a, b):
            return np.einsum("ij,ij->i", a, b) if paired else a @ b.T

        def value(k):
            if k in cache:
                return cache[k]
            if k.startswith("dose"):
                if "basis" not in cache:
                    cache["basis"] = dose_code(x, w)
                tag = k.removesuffix("_core")
                y = product(cache["basis"], w[tag][col])
                if tag != k:
                    m = cache["basis"] @ w[tag + "_mean"]
                    y -= m if paired else m[:, None]
            elif k.endswith(("_category", "_support")):
                base = k.rsplit("_", 1)[0]
                y = (value(base) - w[k + "_shift"][col]) / w[k + "_scale"][col]
            else:
                if "query" not in cache:
                    cache["query"] = np.concatenate(
                        [encode(x, w, f"m{i}_") for i in range(2)], axis=2
                    )
                q = cache["query"]
                if k in ("conditional", "donor_response"):
                    y = product(q[:, 1], w[k][col])
                elif k == "exposure":
                    y = product(q[:, 0], w["field"][col])
                else:
                    u = (
                        value("exposure")
                        if k == "field"
                        else product(q[:, 0], w[k][col])
                    )
                    y = u + 0.30 * value("conditional")
            cache[k] = y
            return y

        return {k: value(k) for k in requested}
