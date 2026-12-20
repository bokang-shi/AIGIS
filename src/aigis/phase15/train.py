"""Refit a selected Phase XV layer from the grouped development tensors.

Each job reads the same predecessor bank as the corresponding fitted layer.
Write model files and held-fold predictions beneath a new private directory.
The reserved evaluations are not inputs to any of these jobs.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import os
import json

import numpy as np


THREADS = dict(
    source=3,
    dense=3,
    graph=4,
    setnet=1,
    boost=4,
    decision=3,
    compete=3,
    message=2,
    switch=2,
    duels=4,
)
NEURAL = ("message", "switch", "setnet")


def arms():
    from ._stack import context15, fuse15, ladder15, adaptive15, portfolio15

    spec = portfolio15.spec("summit")
    tree = lambda typ: [
        k.split("_", 1)[1] for k in fuse15.ARMS if k.startswith(typ + "_")
    ]
    return dict(
        source=["origin"],
        dense=tree("dense"),
        graph=tree("graph"),
        setnet=fuse15.HEADS + ["generalise", "joint", "pharm", "focused"],
        boost=context15.BHEADS + ["complement", "pure", "late"],
        decision=context15.DHEADS,
        compete=ladder15.TAGSET,
        message=adaptive15.PREF,
        switch=spec["sw"],
        duels=spec["duels"],
    )


def training_data():
    from ._stack import routes, base15 as b
    from ._stack.space14 import read, D0

    m, y = routes.input_data()
    folds = read(D0 / "oof_series.npz", ["folds"])["folds"]
    if (
        folds.shape != (21856,)
        or set(folds) != {0, 1, 2, 3}
        or y["y"].shape != (21856, 2637)
        or y["y"].nnz != 23253
    ):
        raise ValueError("Unexpected training split")
    return m, y, b.classes(y), folds


def fit_source(dest):
    from ._stack import heads15, near15, base15
    from .prepare import source_prior
    from ._stack._location import _DATA

    _, y, folds, q, t, u = base15.basic()
    features = heads15.basedata(q, t, u, near15.readnear())
    heads15.source_model(q, y, folds, features, dest)
    path = dest / "log_source_counts.npy"
    if not path.exists():
        with path.open("xb") as fp:
            np.save(fp, source_prior(_DATA), allow_pickle=False)


def fit_sets(tags, dest):
    import torch
    from ._stack import setnet15 as model
    from ._stack.coords15 import persist
    from ._stack.space14 import read
    from ._stack.base15 import K

    torch.set_float32_matmul_precision("high")
    lab = read(K / "pool.npz", ["q", "t", "head"])
    folds, labels = model.training(lab)
    z, names = model.columns(lab)
    for tag in tags:
        cfg = model.configs(tag)
        scores = np.empty((len(lab["q"]), len(model.SetNet.outputs)), "f")
        for j in range(4):
            scores[folds[lab["q"]] == j] = model.fit(
                cfg, j, folds, labels, z, names, dest / tag / f"fold_{j}.pt"
            )
        out = dest / tag / "out.npz"
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite set outputs")
        if not out.exists():
            persist(out, **dict(zip(model.SetNet.outputs, scores.T, strict=True)))


def fit_message(stage, tags, dest):
    import torch
    from ._stack import relset15 as rel, switch15, context15 as ctx
    from ._stack.base15 import K
    from ._stack.space14 import read
    from ._stack.coords15 import persist

    torch.set_float32_matmul_precision("high")
    model = rel if stage == "message" else switch15
    v = read(K / "combined_anchor.npz")
    ix = ctx.baseline(v, rel.N)
    m, y, _, folds = training_data()
    X = ctx.dev(v, ix, m)
    graphs = rel.graphbank()
    batch = rel.annotation(v, ix, y, folds)
    for tag in tags:
        cfg = model.config(tag)
        features = rel.additions(
            dict(X),
            rel.molecular_top("shared", ix) if cfg["joint"] else None,
            np.load(K.parent / "biological/dev_offsets.npy", mmap_mode="r")[ix]
            if cfg["offset"]
            else None,
        )
        names = list(features)
        batch["X"] = rel.gpu(ctx.matrix(features, names).reshape(len(ix), rel.N, -1))
        del features
        scores = np.empty((len(ix), rel.N, 4), "f")
        for j in range(4):
            indices, values = model.fit(cfg, names, batch, graphs, j, dest / tag)
            scores[indices] = values
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite message outputs")
        out = dest / tag / "pred.npz"
        if not out.exists():
            persist(out, score=scores, ix=ix.astype("i4"))


def fit_decision(tags, dest):
    from ._stack import decision15, search15

    members = json.loads((search15.ST / "combined_inputs.json").read_text())
    X, names, lab = decision15.prep(members)
    _, y, orig, folds = training_data()
    for tag in tags:
        decision15.fit(tag, X, names, lab, y, orig[lab["q"]], folds, "stacked", dest)


def fit_context(tags, dest):
    from ._stack import context15 as ctx
    from ._stack.base15 import K
    from ._stack.space14 import read

    v = read(K / "combined_anchor.npz")
    ix = ctx.baseline(v)
    m, y, orig, folds = training_data()
    X = ctx.dev(v, ix, m)
    X.update(ctx.appear(X, v["t"][ix], False))
    for tag in tags:
        ctx.train(v, v["q"], y, ix, X, tag, folds, orig, dest)


def fit_duels(tags, dest):
    from ._stack import context15 as ctx, duel15, ladder15, base15, decision15
    from ._stack.space14 import read, D0

    v, ix, H, D, M, p, B, m, Y = ladder15.load_dev()
    t, q = v["t"], v["q"]
    cnt = decision15.history_rows(t[ix], q[ix])
    X = ctx.bottom(v, ix, m, p, cnt, {k: H[k] for k in ctx.BHEADS}, D)
    nets = {
        k: read(base15.K / "message" / k / "pred.npz", ["score"])["score"]
        for k in ["complete", "first", "respond", "entry"]
    }
    inputs = duel15.packbase(
        v, ix, X, t, p, B, M, H, cnt, np.arange(len(ix)) >= 18324, nets
    )
    y, w, n, _, _ = base15.targets(q, t, Y)
    c = base15.classes(Y)
    f = read(D0 / "oof_series.npz", ["folds"])["folds"]
    for tag in tags:
        duel15.fit(inputs, tag, y[ix], w[ix], n, c, f, dest)


def run(stage, tags, directory):
    from ._stack import boost15, opengrid15

    if stage == "source":
        fit_source(directory)
    elif stage in ("dense", "graph"):
        opengrid15.train(stage, tags, directory)
    elif stage == "setnet":
        fit_sets(tags, directory)
    elif stage == "boost":
        boost15.do_train(tags, directory)
    elif stage == "decision":
        fit_decision(tags, directory)
    elif stage == "compete":
        fit_context(tags, directory)
    elif stage in ("message", "switch"):
        fit_message(stage, tags, directory)
    elif stage == "duels":
        fit_duels(tags, directory)
    else:
        raise ValueError(stage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=THREADS)
    parser.add_argument(
        "output",
        type=Path,
        help="Dedicated, initially absent directory outside the resource tree",
    )
    parser.add_argument(
        "--arm",
        action="append",
        help="Repeat for several heads. Omit to fit all selected heads.",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--threads", type=int)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    out = args.output.resolve()
    if out.is_relative_to(root) or root.is_relative_to(out):
        parser.error("Keep the new fit outside the resource tree")
    os.environ["AIGIS_ROOT"] = str(root)
    stage = args.stage
    options = arms()[stage]
    tags = list(dict.fromkeys(args.arm)) if args.arm else options
    if not set(tags) <= set(options):
        parser.error(f"Select {stage} heads from {options}")
    num = THREADS[stage] if args.threads is None else args.threads
    if num < 1:
        parser.error("Expected a positive thread count")
    os.environ["NT15"] = str(num)
    version = "2.4.6" if stage in NEURAL else "1.26.4"
    if np.__version__ != version:
        parser.error(f"The {stage} training job used NumPy {version}.")
    if stage in NEURAL:
        import torch

        if not torch.cuda.is_available():
            parser.error("Run neural fits on a CUDA worker")
    spec = dict(stage=stage, arms=tags, folds=4, threads=num, numpy=version, format=1)
    meta = out / "job.json"
    if args.resume:
        if not meta.is_file() or json.loads(meta.read_text()) != spec:
            parser.error("Resume only a matching private fit")
    else:
        out.mkdir(parents=True, exist_ok=False)
        with meta.open("x") as fp:
            json.dump(spec, fp, indent=2)
    if (out / "complete.json").is_file():
        print("Already completed", meta)
        return
    subdir = dict(source="heads", dense="open", graph="open").get(stage, stage)
    dest = out / "fusion" / subdir
    dest.mkdir(exist_ok=True, parents=True)
    for tag in tags:
        if stage in ("dense", "graph", "source"):
            break
        folder = dest / "stacked" if stage == "decision" else dest
        (folder / tag).mkdir(parents=True, exist_ok=True)
    from threadpoolctl import threadpool_limits

    with threadpool_limits(1):
        run(stage, tags, dest)
    with (out / "complete.json").open("x") as fp:
        json.dump(spec, fp, indent=2)
    print("Complete", dest)


if __name__ == "__main__":
    main()
