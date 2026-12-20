"""Train the exchange step on doubly withheld nominations.

Inputs are the same historical assets, development cohort and molecular source
specification used to construct the main ranking panels. No evaluation labels
participate in retrieval, conditional likelihoods or selection.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from aigis.phase15.molecular.assets import sha256
from aigis.phase17.competition import columns
from aigis.phase17.ligands.exchange_fit import fit
from aigis.phase17.memory import molecular_views
from aigis.phase17.studies import measured_library
from research.phase17.historical import original
from research.phase17.nested import gather, votes


def features(s):
    base = [
        "leader",
        "front",
        "prior",
        "initial",
        "first",
        "sort",
        "leader_gap",
        "front_gap",
        "prior_gap",
        "initial_gap",
        "prior_strong",
        "initial_strong",
        "measured",
        "record",
        "bio",
        "guard",
        "chem",
        "drug",
        "broad",
        "general",
        "leaderpos",
        "priorpos",
    ]
    extra = [
        "morgan_pos",
        "morgan_neg",
        "count_margin",
        "local_share",
        "distant_share",
        "distant_unusual",
        "local_unusual",
        "local_error",
        "local_surprise",
        "distant_bc",
        "distant_gc",
        "local_gc",
        "self_highmargin",
        "self_uniqueprop",
        "self_uniquemargin",
        "profile_uniqueprop",
        "profile_uniquemargin",
        "cap",
        "conflict",
        "contrast_swing",
        "self_uniquerelative",
        "profile_uniquerelative",
        "distance",
        "profile_highmargin",
    ]
    molecular = [
        "mol_log",
        "mol_best",
        "mol_cut",
        "mol_rank",
        "mol_spread",
        "mol_support",
        "mol_exchange",
    ]
    for k in ("state", "attention", "adjust", "programme"):
        if k + "_dose" in s.names:
            molecular += [
                k + "_" + name
                for name in [
                    "prob",
                    "dose",
                    "domain",
                    "shift",
                    "implied",
                    "weak",
                    "profile",
                    "obs",
                    "lane",
                ]
            ]
    protein = [
        k
        for k in s.names
        if k.startswith(("bio_", "graph_"))
        and k.endswith(
            (
                "active",
                "response",
                "difference",
                "weak",
                "rare",
                "excess",
                "observed",
                "gap",
            )
        )
    ]

    extra += [
        "support",
        "count_pos",
        "count_neg",
        "distant_pos",
        "distant_neg",
        "local_pos",
        "local_neg",
        "nearest",
        "mol_extension",
        "distant_error",
        "simW",
        "simG",
        "mol_condensed",
    ]
    activation = [
        "incumbent",
        "display",
        "acceptance",
        "propensity",
        "m_same",
        "m_potency",
    ]
    for key in ("multiview", "chem", "select"):
        activation += [
            "m_" + key + "_" + suffix for suffix in ("active", "weak", "contrast")
        ]
    return sorted(set(base + extra + molecular + protein + activation))


def training_votes(q, ids, exclusion, fold, neighbors, positive, weak):
    """Use the nearest eligible training ligands in each molecular view."""
    from scipy.sparse import csr_matrix

    ix, scores = neighbors
    idx = ix[q]
    if (
        idx.shape[1] < 32
        or idx.min() < 0
        or idx.max() >= len(fold)
        or np.any(fold[idx] == fold[q, None])
    ):
        raise ValueError("Unexcluded donor fold or missing ligand")
    values = scores[q]
    if not np.isfinite(values).all() or np.any(np.diff(values, axis=1) > 0):
        raise ValueError("Unexpected neighbour order")
    permitted = fold[idx] != exclusion
    top = np.argsort(~permitted, axis=1, kind="stable")[:, :32]
    rows = np.arange(len(q))[:, None]
    keep = permitted[rows, top]
    use = idx[rows, top]
    sim = values[rows, top]
    limit = (keep.sum(1, keepdims=True) - 1).clip(0, 21)
    gap = np.maximum(0.0, sim[:, :1] - np.take_along_axis(sim, limit, 1))
    mass = np.exp(np.where(keep, (sim - sim[:, :1]) * (3.1 / (gap + 0.007)), -np.inf))
    w = mass / mass.sum(1, keepdims=True).clip(min=1.0) ** 0.64
    op = csr_matrix(
        (w.ravel(), use.ravel(), np.arange(len(q) + 1) * 32), shape=(len(q), len(fold))
    )
    op.eliminate_zeros()
    if (fold[op.indices] == exclusion).any():
        raise ValueError("Recipient labels in calibration")

    def estimate(targets):
        y = op @ targets
        return np.log1p(
            10.0
            * np.asarray(
                y[np.repeat(np.arange(len(ids)), ids.shape[1]), ids.clip(min=0).ravel()]
            ).reshape(ids.shape)
        )

    return estimate(positive), estimate(weak)


def prepare(slate, q, fold, excluded, article, ref, history, study):
    if (fold[q] == excluded).any():
        raise ValueError("Training includes the outer test population")
    pos = history.pos[: len(fold)]
    neg = history.neg[: len(fold)]
    library = {
        name: training_votes(q, slate.ids, excluded, fold, ref[name], pos, neg)
        for name in ("multiview", "chem", "select")
    }
    keys, data = columns(slate, article[q], library, study, features(slate))
    target = slate.ids[np.arange(len(q))[:, None], keys]
    if np.any(target < 0):
        raise ValueError("Empty spaces among new candidates")

    def label(matrix):
        return (
            np.asarray(matrix[np.repeat(q, target.shape[1]), target.ravel()]).reshape(
                target.shape
            )
            > 0
        )

    y, n = label(pos), label(neg)
    if (y & n).any():
        raise ValueError("Inconsistent activity label")
    return data, y, n


def train(folder, fields, y, n, *, mode="balanced", seed=17107):
    """Four complementary likelihoods for new admission decisions."""
    folder = Path(folder)
    if mode not in ("balanced", "conditioned"):
        raise ValueError("Unknown cardinality adjustment")
    selected = np.ones_like(y, dtype=bool)
    tasks = [
        (mode + "_reported", mode, y, selected),
        ("binary_reported", "binary", y, selected),
        ("binary_probed", "binary", y | n, selected),
        ("binary_confirmed", "binary", y, y | n),
    ]
    for name, method, truth, valid in tasks:
        digest = folder / (name + ".sha256")
        dest = folder / (name + ".lgb")
        if digest.exists():
            if sha256(dest) != digest.read_text(encoding="utf8"):
                raise ValueError("Saved learner differs from its recorded digest")
            continue
        learner = fit(
            fields,
            np.arange(len(y)),
            truth,
            valid,
            method,
            seed=seed,
            rounds=65 if method == "binary" else 39,
        )
        tmp = dest.with_suffix(".writing")
        learner.save_model(str(tmp))
        if dest.exists() and sha256(dest) != sha256(tmp):
            raise FileExistsError("A different model already exists")
        tmp.replace(dest)
        digest.write_text(sha256(dest), encoding="utf8")
        print(name, sha256(dest), flush=True)


def recall(net, panel, device):
    """Select a large neighbourhood in the fixed historical latent space."""
    import torch

    with np.load(panel, allow_pickle=False) as d:
        fold = d["fold"]
        fp, g, t = (d[k] for k in ("packed", "graph", "language"))
    blocks = [
        molecular_views(
            net, fp[i : i + 256], g[i : i + 256], t[i : i + 256], device, extra=True
        )
        for i in range(0, len(fp), 256)
    ]
    bank = tuple(torch.cat(x, 0) for x in zip(*blocks, strict=True))
    del blocks
    names = ("multiview", "chem", "select")
    arrays = {
        k: (np.empty((len(fold), 112), "i4"), np.empty((len(fold), 112), "f"))
        for k in names
    }
    with torch.inference_mode():
        for k in range(4):
            u = np.flatnonzero(fold == k)
            train = np.flatnonzero(fold != k)
            if len(train) < 112:
                raise ValueError("Insufficient reference library")
            refs = [x[train].T.contiguous() for x in bank]
            for j in range(0, len(u), 224):
                ix = u[j : j + 224]
                r = [x[ix] @ v for x, v in zip(bank, refs, strict=True)]
                mixed = 0.38 * r[0] + 0.35 * r[1] + 0.14 * r[2] + 0.13 * r[3]
                alt = (
                    0.31 * r[1] + 0.28 * r[4] + 0.16 * r[5] + 0.12 * r[2] + 0.13 * r[6]
                )
                for name, metric in zip(names, (mixed, r[1], alt), strict=True):
                    val, where = metric.topk(112, dim=1)
                    arrays[name][0][ix] = train[where.cpu().numpy()]
                    arrays[name][1][ix] = val.cpu().numpy()
    return arrays


def training_data(assets, panel, sources, packed, cache, dest, holdout, device, mode):
    """Regenerate the shared conditioning panel once for one held group."""
    import torch

    from aigis.phase17.ensemble import network
    from aigis.phase17.neighbours import retrieve

    if holdout not in range(4):
        raise ValueError("Invalid fold")
    source = json.loads(sources.read_text(encoding="utf8"))
    weight = Path(source["historical"]["attention"][0])
    batch, history = original(assets, panel)
    k = holdout
    identity = {
        str(i): sha256(cache / f"group{i}" / "committed.json") for i in votes(k + 6)
    }
    settings = {
        "panel": sha256(panel),
        "packed": sha256(packed),
        "attention": sha256(weight),
        "fold": k,
        "mode": mode,
        "training": identity,
    }
    dest.mkdir(parents=True, exist_ok=True)
    manifest = dest / "fit.json"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf8")) != settings:
            raise ValueError("Conflicting run parameters")
    else:
        manifest.write_text(json.dumps(settings, indent=2), encoding="utf8")
    ref = recall(network(weight, device), panel, device)
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    fold = batch.fold
    q, slate = gather(cache, k, fold, training=True)
    library = np.load(packed, mmap_mode="r", allow_pickle=False)
    history_study = measured_library(assets, len(library))
    z = []
    for j in range(0, len(q), 160):
        v = slice(j, j + 160)
        idx, sim = retrieve(batch.fp[q[v]], library, device=device)
        z.append(history_study.contrasts(idx, sim, slate.ids[v]))
    outcomes = tuple(np.concatenate(b) for b in zip(*z, strict=True))
    fields, y, n = prepare(slate, q, fold, k, batch.article, ref, history, outcomes)
    from aigis.phase17.competition import nominate

    slots, _ = nominate(slate, batch.article[q])
    target = np.take_along_axis(slate.ids, slots, axis=1)
    return fields, y, n, q, target


def run(assets, panel, sources, packed, cache, dest, holdout, device, mode):
    fields, y, n, _, _ = training_data(
        assets, panel, sources, packed, cache, dest, holdout, device, mode
    )
    train(dest, fields, y, n, mode=mode)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("assets", "panel", "sources", "packed", "cache", "dest"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--holdout", type=int, required=True)
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--mode", choices=["conditioned", "balanced"], default="balanced")
    run(**vars(cli.parse_args()))


if __name__ == "__main__":
    main()
