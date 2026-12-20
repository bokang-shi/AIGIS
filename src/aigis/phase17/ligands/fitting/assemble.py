"""From aligned training-only neighbours to a query and its ranked target IDs.

All target positions are zero-based on a shared registry. old and wide refer
to the core reference and supplementary pharmacological evidence. To train
the supplementary profile, supply the *core* slate plus supplemental donors.
At inference, that profile receives the expanded slate at all 64 positions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ..conditional17 import prevalence
from ..query17 import MoleculePanel, Responses, order
from ..support17 import unique, weights
from .candidates import COLUMNS, collect
from .committee import predict_heads

K = 64


def maps(Y, idx, loc):
    n, V, D = idx.shape
    T = Y.shape[1]
    # Convert catalogue coordinates to local positions without materialising
    # a batch by donor by catalogue tensor.
    selectors = np.full((n, T), -1, "i2")
    selectors[np.arange(n)[:, None], loc] = np.arange(K, dtype="i2")
    cells = Y[idx.ravel()].tocoo()
    col = selectors[cells.row // (V * D), cells.col]
    ok = col >= 0
    support = np.zeros((idx.size, K), "u1")
    support[cells.row[ok], col[ok]] = 1
    return support.reshape(n, V, D, K)


def fields(ids, scores, M, degrees, scaff):
    n, V, D = ids.shape
    size = degrees[ids]
    avail = scores > -1.0
    same = ids.reshape(n, -1)
    c = scaff[ids]
    views = []
    for j in range(V):
        views.append(
            (same[:, :, None] == ids[:, None, j, :]).any(2).reshape(n, V, D)
            * avail[:, j, :1, None]
        )
    overlap = np.stack(views, axis=-1).astype("f")
    shared = (c[:, :, :, None] == c[:, :, None, :]).sum(-1)
    earlier = np.tril(np.ones((D, D), "?"), k=-1)
    duplicated = ((c[:, :, :, None] == c[:, :, None, :]) & earlier).sum(-1)
    hits = M.sum(-1)
    valid = M * avail[..., None]
    present = valid.sum((1, 2))[:, None, None, :]
    support = (valid * (present - 1.0)).sum(-1) / np.maximum(1.0, hits)
    raw = np.stack(
        np.broadcast_arrays(
            3.0 * scores,
            10.0 * (scores - scores[:, :, :1]),
            (scores - scores[:, :, -1:]) * 6.0,
            -np.log(1.0 + np.arange(D)),
            np.log(size),
            np.log1p(hits),
            hits / size,
            np.log1p(shared),
            np.log1p(duplicated),
            np.log1p(support),
            np.minimum(support, 4.0),
            overlap.sum(-1),
        ),
        axis=-1,
    ).astype("f")
    return np.concatenate([raw, overlap], axis=-1), avail


def links(y, idx, ids):
    n, d = idx.shape
    k = ids.shape[1]
    lookup = np.full((n, y.shape[1]), -1, np.int16)
    lookup[np.arange(n)[:, None], ids] = np.arange(k)
    z = y[idx.ravel()].tocoo()
    col = lookup[z.row // d, z.col]
    out = np.zeros((n * d, k), "u1")
    keep = col >= 0
    out[z.row[keep], col[keep]] = 1
    return out.reshape(n, d, k)


def extra_view(matches, width=128):
    ids = matches["index"]
    valid = matches["observed"][ids]
    breadth = matches["breadth"][ids]
    order = np.broadcast_to(np.arange(ids.shape[1]), ids.shape)
    nearest = np.argsort(~valid * 1024 + order, axis=1)[:, : width * 3 // 4]
    broad = breadth >= 5
    taken = np.zeros_like(broad)
    np.put_along_axis(taken, nearest, True, axis=1)
    # Avoid duplicates even if the 5+ shortlist is exhausted.
    other = np.argsort(taken * 2048 + (~broad) * 512 + (~valid) * 512 + order, axis=1)[
        :, : width // 4
    ]
    ind = np.column_stack([nearest, other])
    assert np.all(np.diff(np.sort(ind, axis=1), axis=1) > 0)
    return ind


def aligned_columns(raw, names):
    """Keep the same 88 baseline fields in identical order across settings."""
    if len(names) != len(set(names)) or raw.shape[-1] != len(names):
        raise ValueError("Invalid column names or matrix width.")
    return np.ascontiguousarray(raw[:, :, [names.index(key) for key in COLUMNS]])


@torch.no_grad()
def molecular_outputs(query, experts, target_count, *, device="cpu"):
    """Evaluate the four supplied molecular networks over the catalogue."""
    packed = torch.as_tensor(query, device=device, dtype=torch.uint8)
    valid = torch.as_tensor(target_count, device=device) > 0
    if int(valid.sum()) < 256:
        raise ValueError("Expected at least 256 targets with training examples.")
    results = {}
    for key in ("base", "refwide", "set", "wide"):
        net = experts[key].to(device).eval()
        score = net(packed).masked_fill(~valid, -900.0)
        values, ids = score.topk(256, 1)
        results[key] = {"loc": ids.short().cpu().numpy(), "score": values.cpu().numpy()}
    return results


def _similarity(gram, bits, lookup, selected, observed):
    x = np.asarray(lookup(selected))
    if x.shape != selected.shape + (5, 256):
        raise ValueError("Expected a 5-by-256 byte fingerprint pack for each supplied donor.")
    g = gram(np.concatenate([bits[:, None], x], axis=1))
    np.testing.assert_allclose(g[:, 0, 1:], observed, rtol=0.0, atol=2.0e-5)
    return g


def assemble(
    query, ids, projected, driver, neighbors, geometry, scaffold_ids, lookup, gram, deletion
):
    """Build 144 latent witnesses and a separate 96+48 local chemical kernel."""
    if ids.shape != (len(query), 64) or projected.shape != ids.shape + (88,):
        raise ValueError("A 64-position slate and aligned molecular features are required.")
    donor, value, chosen, sims = [], [], [], []
    for path, kind, size in [("all", "all", 96), ("multi5", "panel", 48)]:
        d = neighbors[path]
        donor.append(d["index"][:, :24])
        value.append(d["sim"][:, :24])
        chosen.append(d["index"][:, :size])
        sims.append(d["sim"][:, :size])
        for key in ("graph", "text"):
            bank = geometry[key]
            donor.append(bank[kind + "_i"][:, :24])
            value.append(np.where(bank["valid"][:, None], bank[kind][:, :24], -2.0))
    donor = np.stack(donor, axis=1)
    value = np.stack(value, axis=1)
    active = maps(driver.Y, donor, ids)
    degree = np.diff(driver.Y.indptr)
    notes, valid = fields(donor, value, active, degree, scaffold_ids)
    notes = notes.reshape(-1, 144, 18)[:, :, [0, 1, 3, 4, 2, 7, 8, 11, 12, 13, 14, 15]]
    selected = np.column_stack(chosen)
    g = _similarity(gram, query, lookup, selected, np.column_stack(sims))
    keep = unique(selected)
    dual, variance = weights(g, keep)
    hit = links(driver.Y, selected, ids)
    influence = deletion(g, hit, keep)
    return MoleculePanel(
        projected,
        COLUMNS.index("spectrum_vote"),
        notes,
        valid.reshape(-1, 144),
        (active * valid[..., None]).reshape(-1, 144, 64),
        hit,
        driver.degree[selected],
        dual,
        variance,
        influence,
    )


@dataclass
class MeasurementBank:
    """CSR labels of shape [reference molecules, targets]. Unmeasured means both zero."""

    active: object
    weak: object
    lookup: object
    interpolate: object

    def __post_init__(self):
        a, w = self.active, self.weak
        if a.shape != w.shape or a.multiply(w).nnz:
            raise ValueError("Active and weak must be disjoint with the same axes.")
        self.positive = np.diff(a.indptr)
        self.negative = np.diff(w.indptr)
        self.breadth = self.positive + self.negative
        self.fraction = prevalence(
            np.bincount(a.indices, minlength=a.shape[1]),
            np.bincount(w.indices, minlength=w.shape[1]),
        )

    def response(self, query, ids, nearest, gram):
        rank = extra_view(
            {"index": nearest["index"], "observed": self.breadth > 0, "breadth": self.breadth}
        )
        idx = np.take_along_axis(nearest["index"], rank, axis=1)
        if (np.diff(np.sort(idx, axis=1), axis=1) == 0).any():
            raise ValueError("Duplicate measurements in one query.")
        values = np.take_along_axis(nearest["sim"], rank, axis=1)
        active = links(self.active, idx, ids)
        weak = links(self.weak, idx, ids)
        g = _similarity(gram, query, self.lookup, idx, values)
        features = self.interpolate(g, active, weak, self.fraction[ids])
        return Responses(
            values, rank, active, weak, self.positive[idx], self.negative[idx], features
        )


@dataclass
class Retrieval:
    """All inputs are paired by query before nomination. Only the selected evidence bank is used."""

    driver: object
    lookup: object
    scaffold_ids: np.ndarray
    gram: object
    deletion: object
    measured: MeasurementBank | None = None

    def propose(
        self,
        query,
        neural,
        neighbors,
        catalogue,
        partially_scaled,
        geometry,
        *,
        response_windows=None,
        fit_profile=False,
    ):
        if (self.measured is None) != (response_windows is None):
            raise ValueError("Supply measured windows exactly when an extra bank is available.")
        extra = None
        if self.measured is not None and not fit_profile:
            extra = ((self.measured.active, self.measured.weak), response_windows)
        ids, x, names, _ = collect(
            self.driver,
            neighbors,
            neural,
            catalog=catalogue,
            witness=partially_scaled,
            wide=extra,
        )
        panel = assemble(
            query,
            ids,
            aligned_columns(x, names),
            self.driver,
            neighbors,
            geometry,
            self.scaffold_ids,
            self.lookup,
            self.gram,
            self.deletion,
        )
        observed = None
        if self.measured is not None:
            observed = self.measured.response(query, ids, response_windows, self.gram)
        return ids, x, names, panel, observed

    def predict(self, heads, profiles, columns, *args, workers=1, **kwargs):
        ids, x, names, panel, obs = self.propose(*args, fit_profile=False, **kwargs)
        if tuple(names) != tuple(columns):
            raise ValueError("The prediction fields do not match the fitted tree columns.")
        raw = predict_heads(heads, x, workers=workers)
        return order(profiles, panel, ids, self.driver.count, raw, obs, policy="equal")
