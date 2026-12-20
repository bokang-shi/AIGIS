"""Regenerate General feature banks from refitted heads and private retrieved neighbours.

This optional HPC route retains the historical cohort masks, neighbour identities and
similarities. It never includes the identity of an assayed protein in the nominations.
"""

import json

import numpy as np
import pandas as pd
import torch

from ..molecular.assets import Assets, read
from ..molecular.direct_fit import SEEDS, checkpoint
from ..molecular.encoders import matmul
from .data import HEADS, save


def _load(path, device):
    doc = read(path)
    cfg = json.loads(doc.pop("_cfg").tobytes())
    if cfg["completed"] != 15:
        raise ValueError("A fitted General expert is incomplete")
    weights = {k: torch.as_tensor(v, device=device) for k, v in doc.items()}
    if not cfg.get("materialised", True):
        b = cfg["sharing"]
        if b["mode"] != "fixed":
            raise ValueError("Unexpected shared projection")
        w = weights["head.weight"].reshape(7, 2637, -1)
        for j in b["tasks"]:
            w[j] = torch.add(w[j] * np.sqrt(1.0 - b["b"] ** 2), w[6], alpha=b["b"])
    return weights


def direct_models(root, k, early, device):
    routes = (
        {"cb": "cb"}
        if k == "cb"
        else {
            "expanded": "early" if early else "expanded",
            "fastdecision": "earlier_fastdecision" if early else "fastdecision",
        }
    )
    return {
        lane: [_load(checkpoint(root, name, s), device) for s in SEEDS]
        for lane, name in routes.items()
    }


@torch.no_grad()
def raw(models, fp, device):
    from .._stack.directheads import decode, predict

    x = decode(torch.as_tensor(fp, device=device))
    return {
        tag: torch.stack([predict(w, x) for w in members]).mean(0).cpu().numpy()
        for tag, members in models.items()
    }


def bank_rows(bank, out, k, ds, device):
    """One 96-candidate table per cohort and source combination. Write in bounded chunks."""
    from .._stack.portbank import rows

    directory = out / bank.relative(bank.port) / k / ds
    directory.mkdir(exist_ok=False, parents=True)
    fp = bank.features(ds)
    n = len(fp)
    early = ds == "calib"
    models = direct_models(out, k, early, device)
    sources = ["B", "C"]
    if k != "cb":
        sources.append("P21" if early else "P23")
    hits = {
        s: read(
            bank.legacy / f"analogues/hits/{s}/{ds}.npz", "sim", "index", "tanimoto"
        )
        for s in sources
    }
    records = bank.data(ds)
    q = records.q.to_numpy(dtype=np.int32)
    t = records.t.to_numpy(dtype=np.int32)
    ids = np.empty((n, 96), "i2")
    if np.any((q < 0) | (q >= n)):
        raise ValueError("Invalid query coordinates")
    tmp = directory / "main.partial"
    with matmul("high" if torch.device(device).type == "cuda" else "highest"):
        for base in range(0, n, 384):
            z = raw(models, fp[base : base + 384], device)
            for j in range(base, min(base + 384, n), 192):
                subset = slice(j, min(j + 192, n))
                pick = (q >= j) & (q < j + 192)
                h = {
                    s: {a: v[subset] for a, v in data.items()}
                    for s, data in hits.items()
                }
                scores = {s: v[j - base : j - base + 192] for s, v in z.items()}
                ix, names, values, probes = rows(
                    k, early, scores, h, q[pick] - j, t[pick]
                )
                if j == 0:
                    columns = names
                    x = np.lib.format.open_memmap(
                        tmp, mode="w+", shape=(n, 96, len(names)), dtype="f"
                    )
                    p = np.empty((len(q), len(names)), "f")
                np.testing.assert_array_equal(columns, names)
                x[subset], p[pick], ids[subset] = values, probes, ix
    match = ids[q] == t[:, None]
    keep = match.any(1)
    np.testing.assert_allclose(x[q[keep], match[keep].argmax(1)], p[keep], atol=1.0e-6)
    x.flush()
    del x
    tmp.rename(directory / "main.npy")
    save(directory / "index.npz", cols=columns, ids=ids, q=q, t=t, probe=p)


def _tree_scores(port, k, cols):
    import lightgbm as lgb

    from .._stack.portlearn import estimate, subset
    from .._stack.portmix import default

    params = {}
    for head, stages in default().items():
        ((spec, seed, iteration),) = stages
        tree = lgb.Booster(
            model_file=str(port / k / f"models/{spec}/{head}_{seed}.txt")
        )
        idx = subset(cols, spec)
        np.testing.assert_array_equal(cols[idx], tree.feature_name())
        params[head] = (tree, idx, iteration)

    def score(x):
        return {
            name: estimate((tree, idx), x, [it])[0]
            for name, (tree, idx, it) in params.items()
        }

    return score


def _source_tags(bank, ds, n):
    if ds == "23":
        return np.repeat("all", n)
    veto = pd.read_table(bank.veto, na_filter=False)
    rows = veto[veto.source.eq("D") if ds == "dm" else veto.source.ne("D")].sort_values(
        "q"
    )
    np.testing.assert_array_equal(rows.q, np.arange(n))
    return rows.source.to_numpy()


def _gate(assets, fp, tags):
    from .gate import features

    x = features(fp)
    result = np.zeros(len(fp), "f")
    for tag in np.unique(tags):
        b = read(assets.outputs.parent.parent / f"regime/combined/{tag}.npz", "b")["b"]
        pick = tags == tag
        result[pick] = x[pick] @ b[1:] + b[0]
    return result


def _preference(port, k, cols):
    from .._stack.portprefs import descriptors

    models = {}
    for axis, name in (("global", "global_0.12_5"), ("full", "full_0.5_1")):
        z = read(port / f"correction/{k}_{axis}.npz")
        j = list(z["models"]).index(name)
        models[axis] = (
            z["fields"],
            dict(zip(z["holds"], z["coeff"][:, j], strict=True)),
        )

    def scores(x, tags):
        for axis, (fields, m) in models.items():
            values, names = descriptors(k, x, cols, axis)
            np.testing.assert_array_equal(fields, names)
            a = np.zeros(x.shape[:-1], "f")
            for source in np.unique(tags):
                take = tags == source
                a[take] = values[take] @ m[source]
            yield a

    return scores


@torch.no_grad()
def _auxiliary(assets, fp, ids, q, t, device):
    from .._stack.portable_select import broad0
    from .._stack.publicfit import inference, make

    selected = {}
    probes = {}
    for head in HEADS:
        path = assets.outputs / f"public_fits/B/{head}_8251/best.pt"
        z = torch.load(path, map_location="cpu", weights_only=True)
        p = z["options"]
        model = make(p, z["t"]).to(device)
        model.load_state_dict(z["params"])
        values = inference(
            model, torch.as_tensor(fp, device=device), p["n"], p["scale"]
        )
        logp = broad0(values, head)
        selected[head] = np.take_along_axis(logp, ids, axis=1)
        probes[head] = logp[q, t]
        del values, logp
    return selected, probes


def selector_rows(bank, out, k, ds, device):
    from .._stack.portable_select import features0
    from .._stack.portmix import matrix0

    assets = Assets(out)
    port = assets.outputs / "portable"
    z = read(port / k / ds / "index.npz")
    cols, ids, q, t = (z[v] for v in ("cols", "ids", "q", "t"))
    fp = bank.features(ds)
    tags = _source_tags(bank, ds, len(fp))
    gate = _gate(assets, fp, tags)
    with matmul("high" if torch.device(device).type == "cuda" else "highest"):
        selected, probes = _auxiliary(assets, fp, ids, q, t, device)
    trees = _tree_scores(port, k, cols)
    preference = _preference(port, k, cols)
    entries = np.load(port / k / ds / "main.npy", mmap_mode="r")

    def emit(x, idx, broad, g):
        h, c = matrix0(trees(x), x, cols, g)
        first, second = preference(x, idx)
        features = features0(h, x, cols, first, second, broad)
        if not np.isfinite(features).all():
            raise FloatingPointError("Invalid selector features")
        return features, c

    values = np.empty((len(fp), 96, 16), "f")
    gate_fields = np.empty((len(fp), 3), "f")
    for j in range(0, len(fp), 384):
        sl = slice(j, j + 384)
        values[sl], gate_fields[sl] = emit(
            entries[sl], tags[sl], {h: z[sl] for h, z in selected.items()}, gate[sl]
        )
    measured, _ = emit(z["probe"], tags[q], probes, None)
    save(
        port / f"select/{k}_{ds}.npz",
        x=values,
        p=measured,
        c=gate_fields,
        ids=ids,
        q=q,
        t=t,
    )
