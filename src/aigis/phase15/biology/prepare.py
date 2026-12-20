"""Rebuild Phase XV biological calibration or Broad links from historical inputs."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.sparse import diags

from ._calibration import moments
from ._resources import TAGS, directory, fitted, read, sparse_axis, wide_associations
from ._retrieval import NativeScan, _gather, scan_targets
from ._sparse import choose


def anchor_indices(root, size=3072, seed=99482):
    """Sample the original early W panel, retaining one occurrence per molecular key."""
    folder = directory(root, "W", "early").parent
    valid = read(folder / "parts.npz", "early")["early"]
    table = read(folder / "table.npz", "key", "y1")
    if np.any((table["y1"][valid] <= 0) | (table["y1"][valid] > 2019)):
        raise ValueError("The historical calibration bank must end in 2019.")
    keys = table["key"][valid]
    sample = np.random.default_rng(seed).choice(len(keys), size=size * 2, replace=False)
    _, first = np.unique(keys[sample], return_index=True)
    anchors = sample[np.sort(first)][:size]
    if len(anchors) != size:
        raise ValueError("Insufficient chemically distinct anchors.")
    return anchors


def fit_profile(features, values, good):
    """Remove exact self matches, then fit the historical multi-output ridge baseline."""
    y = values.copy()
    i, j = np.where(y > 0.9999)
    if len(i):
        y[i, j] = y.mean(0)[j]
    used = y[:, good]
    cov = np.column_stack([features, used.mean(1), used.std(1)])
    avg = cov.mean(0)
    magnitude = cov.std(0).clip(0.00001)
    design = np.column_stack([np.ones(len(features), "f"), (cov - avg) / magnitude])
    gram = design.T @ design + np.eye(design.shape[1], dtype="f") * 12.0
    gram[0, 0] -= 12.0
    beta = np.linalg.solve(gram, design.T @ y)
    residual = y - design @ beta
    scale = residual.std(0).clip(0.018)
    return dict(avg=avg, mag=magnitude, beta=beta, scale=scale), (
        residual / scale
    ).clip(-3.0, 4.0)


def fit_conditional(residual, neighbours=32):
    """Regress out the correlated response of other targets in the ligand-only panel."""
    z = residual - residual.mean(0, keepdims=True)
    cor = (z.T @ z) / len(z)
    idx = np.arange(len(cor))
    diag = np.diag(cor).copy()
    cor[idx, idx] = -np.inf
    sel = choose(cor, neighbours)
    cor[idx, idx] = diag
    rows = (
        cor[sel[:, :, None], sel[:, None, :]]
        + np.eye(neighbours, dtype="f")[None, :, :] * 0.40
    )
    b0 = cor[idx[:, None], sel]
    v = np.linalg.solve(rows, b0[:, :, None])[:, :, 0].clip(-0.22, 0.6)
    var = diag - 2 * (b0 * v).sum(1) + np.einsum("ij,ijk,ik->i", v, rows, v)
    return dict(
        sel=sel.astype("i2"), v=v, scale0=np.sqrt(var.clip(0.30)), cor=b0.clip(0.0, 1.0)
    )


def fit_calibration(root, era="all", *, native=None):
    """Prepare all original anchor fields for one horizon without evaluation data."""
    idx = anchor_indices(root)
    path = directory(root, "W", "early") / "matrix.npy"
    rows, inverse = np.unique(idx, return_inverse=True)
    five = _gather(path, rows)[inverse].view("u1")
    x = moments(five)
    t = sparse_axis(root)
    pos, neg, counts = scan_targets(root, five, t, "W", era, native=native)
    out = dict(anchor=idx, t=t, cp=counts[0], cn=counts[1])
    values = dict(
        mix=0.76 * pos[:, :, 0] + 0.10 * pos[:, :, 1] + 0.14 * pos[:, :, 2],
        hi=pos[:, :, 0],
        second=pos[:, :, 1],
        morgan=pos[:, :, 2],
        weak=neg,
    )
    for key, scores in values.items():
        valid = counts[int(key == "weak")] > 0
        cfg, residual = fit_profile(x, scores, valid)
        out.update({key + "_" + k: v for k, v in cfg.items()})
        if key == "mix":
            out.update(fit_conditional(residual))
    return out


def fit_links(active, weak):
    """Estimate the six historical Broad channels on its complete target catalogue."""
    if (
        active.shape != weak.shape
        or active.multiply(weak).nnz
        or np.diff(active.indptr).min() == 0
    ):
        raise ValueError("Invalid Broad active/weak reference alignment.")
    a, b = active.astype("f"), weak.astype("f")
    both = a + b
    both.sort_indices()
    weight = np.diff(both.indptr).astype("f") ** -0.5
    weighted = diags(weight)
    shared = both.T @ (weighted @ both)
    shared.setdiag(0)
    shared.eliminate_zeros()
    shared = shared.tocsr()
    shared.sort_indices()
    positive = a.T @ (weighted @ a)
    positive.sort_indices()
    observed = a.T @ (weighted @ both)
    observed.sort_indices()

    def mass(matrix):
        return np.asarray(matrix.sum(0)).ravel().astype("f")

    node, tested = mass(weighted @ a), mass(weighted @ both)
    prior = (node + 1.5) / (tested + 3.0)
    edges = shared.tocoo(copy=False)
    width = a.shape[1]
    features = np.empty((len(edges.data), 6), "f")

    def at(matrix, i, j):
        return np.asarray(matrix[i, j]).reshape(-1).astype("f")

    # Restrict temporary arrays to the current group of edges.
    for start in range(0, len(features), 131072):
        sl = slice(start, start + 131072)
        i, j = edges.row[sl], edges.col[sl]
        aa, ao = at(positive, i, j), at(observed, i, j)
        oa, oo = at(observed, j, i), edges.data[sl]
        wo, wa = (oo - ao).clip(0), (oa - aa).clip(0)
        rate_a = (aa + 3 * prior[j]) / (ao + 3)
        rate_w = (wa + 3 * prior[j]) / (wo + 3)
        features[sl, 0] = aa / np.sqrt((node[i] + 0.5) * (node[j] + 0.5))
        features[sl, 1] = oo / np.sqrt((tested[i] + 0.5) * (tested[j] + 0.5))
        features[sl, 2] = rate_a - prior[j]
        features[sl, 3] = (rate_a - rate_w) * np.sqrt(wo * ao / ((wo + 2) * (ao + 2)))
        features[sl, 4] = (ao + 0.3) / (node[i] + 6)
        features[sl, 5] = np.log1p(oo)
    return dict(
        e=edges.row.astype("i4") * width + edges.col,
        features=features,
        active=mass(a),
        weak=mass(b),
        p=prior,
    )


def verify(path, data):
    """Compare fitted arrays by key. Small BLAS differences are checked numerically."""
    delta = 0.0
    with np.load(path, allow_pickle=False) as archive:
        if set(data) != set(archive.files):
            raise ValueError("Rebuilt and archived parameter names differ.")
        for key, value in data.items():
            old = archive[key]
            if value.shape != old.shape or value.dtype != old.dtype:
                raise ValueError(
                    f"Rebuilt and archived shapes or dtypes differ in {key}."
                )
            if value.dtype.kind == "f":
                if not np.isfinite(value).all():
                    raise ValueError(f"Nonfinite fitted values in {key}.")
                np.testing.assert_allclose(
                    value, old, rtol=3e-6, atol=3e-6, err_msg=key
                )
                delta = max(delta, float(np.max(np.abs(value - old))))
            else:
                np.testing.assert_array_equal(value, old, err_msg=key)
    print(
        f"Verified {len(data)} arrays for {path.name}, maximum absolute difference {delta:.8g}"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, required=True, help="Private Phase XV runtime root."
    )
    parser.add_argument("--stage", choices=["calibration", "links"], required=True)
    parser.add_argument("--era", choices=["all", "early", "both"], default="all")
    parser.add_argument(
        "--native",
        type=Path,
        help="Trusted local scan library for faster anchor fitting.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="New private staging root, preserving the relative layout.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Compare with the frozen arrays without replacing them.",
    )
    args = parser.parse_args(argv)
    if not args.verify and not args.output:
        parser.error("Specify --verify or --output.")
    root = args.root.resolve(strict=True)
    native = NativeScan(args.native) if args.native else None
    for era in ("all", "early") if args.era == "both" else (args.era,):
        if args.stage == "calibration":
            source = fitted(root) / f"anchor_{TAGS[era]}.npz"
        else:
            source = directory(root, "W", era) / "links.npz"
        if args.output:
            dest = args.output / source.relative_to(root)
            if dest.exists() or dest.resolve() == source.resolve():
                raise FileExistsError(
                    f"Choose a new private output root for {source.name}."
                )
        if args.stage == "calibration":
            data = fit_calibration(root, era, native=native)
        else:
            data = fit_links(*wide_associations(root, era, full=True))
        if args.verify:
            verify(source, data)
        if args.output:
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("xb") as stream:
                np.savez_compressed(stream, **data)
            print("Saved", dest)
        del data


if __name__ == "__main__":
    main()
