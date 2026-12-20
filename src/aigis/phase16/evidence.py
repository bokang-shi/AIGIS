"""Features of each nominee and predicted pharmacological evidence. The two
32-channel designs act on different candidate sets and have separate fitted parameters.
"""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import expit, log_expit, softmax

from .series import pad

keys = (
    "leader",
    "front",
    "prior",
    "initial",
    "first",
    "sort",
    "measured",
    "record",
    "bio",
    "guard",
    "chem",
    "drug",
)


def local_columns(x, support):
    ids = x["ids"]
    for key in keys + ("leaderpos", "priorpos", "source"):
        yield key, x[key]
    for name in ("broad", "general"):
        table = np.zeros(ids.shape, "f")
        for j in range(10):
            table += ((ids == x[name][:, j, None]) / (j + 1)).astype("f")
        yield name, table
    supp = np.log1p(support[ids]).astype("f")
    yield "support", supp
    yield "supportnorm", supp - supp.mean(1, keepdims=True)
    for j, v in enumerate("BCPW"):
        yield "sim" + v, x["dist"][:, j, None]
    yield "simpeak", x["dist"].max(1, keepdims=True)
    for j in range(3):
        yield f"origin{j}", x["src"][:, j, None]
    for key in ("leader", "front", "prior", "initial", "record", "drug", "measured"):
        z = x[key]
        picks = z.max(1, keepdims=True)
        yield key + "max", picks
        yield key + "gap", z - picks
        if key in ("leader", "prior", "front"):
            sortedz = -np.sort(-z, 1)
            yield key + "vs10", z - sortedz[:, 9, None]
            yield (
                key + "margin",
                np.where(z == picks, picks - sortedz[:, 1, None], z - picks),
            )
            yield key + "mass", expit(z).sum(1, keepdims=True)
    for k, j in [
        ("leader", "prior"),
        ("leader", "first"),
        ("front", "initial"),
        ("initial", "sort"),
        ("record", "prior"),
        ("measured", "drug"),
    ]:
        yield k + "Minus" + j, x[k] - x[j]
    yield "rankcontrast", np.log1p(x["leaderpos"]) - np.log1p(x["priorpos"])
    yield "both", ((x["leaderpos"] < 10) & (x["priorpos"] < 10)).astype("f")


def local_design(z, support):
    columns = list(local_columns(z, support))
    return [name for name, v in columns], np.stack(
        [np.broadcast_to(v, z["ids"].shape) for name, v in columns], -1
    ).astype("f")


LOCAL = ("cond", "record", "active", "weak", "resid", "cost", "xe")
RELATIONS = ("measure", "active", "conditional", "component", "risk")


def predict_locals(z, support, models, threads):
    cols, x = local_design(z, support)
    x = x.reshape(-1, len(cols))
    out = {}
    for name in LOCAL:
        tree = models[name]
        if tree.feature_name() != cols:
            raise ValueError(f"Incompatible tree columns for {name}")
        # Weighted mixture of the 49, 104 and 181 iteration checkpoints.
        pred = 0.0
        for prob, start, duration in [(1.0, 0, 49), (0.5, 49, 55), (0.15, 104, 77)]:
            sub = tree.predict(
                x,
                num_threads=threads,
                raw_score=True,
                start_iteration=start,
                num_iteration=duration,
            )
            pred = pred + prob * sub.reshape(-1, 32).astype("f")
        if name == "resid":
            prior = z["prior"] * 0.67 + z["leader"] * 0.33
            order = z["front"] * 0.61 + z["initial"] * 0.39
            pred += 0.86 * prior + 0.19 * order
        out[name] = pred
    return out


def corrections(z, pred):
    def predict(k):
        # Match the blending arithmetic used by the cross-fitted model.
        x = pred[k]
        return 0.5 * x + 0.35 * x + 0.15 * x

    def norm(x):
        return x - x.mean(1, keepdims=True)

    xp, xf = z["prior"], z["initial"]
    avg = 0.5 * norm(z["front"]) + 0.5 * norm(xf)
    cond = predict("cond")
    hh = predict("weak")
    ex = 0.32 * predict("active") + 0.43 * predict("resid") + 0.25 * predict("cost")
    learned = log_expit(predict("record")) + log_expit(cond)
    out = {
        "conditional": norm(log_expit(cond)),
        "active": norm(ex) - norm(xp),
        "leader": norm(z["leader"]) - norm(xp),
        "observed": norm(learned) - norm(xp),
        "risk": -norm(np.tanh(hh + 3.5)),
        "purity": norm(ex - hh),
        "xe": norm(predict("xe")) - avg,
        "guard": norm(-expit(0.8 * hh - 0.4 * ex + 1.0)),
        "switch": norm(xf) - norm(xp),
        "other": norm(z["front"]) - norm(xf),
    }
    return {k: np.clip(v, -5, 5) for k, v in out.items()}


def individual_design(z, support, delta):
    ids = z["ids"]
    n, b = ids.shape
    q = z["src"][:, 2:3]
    art = z["src"][:, 1:2]
    conf = expit(16.0 * (0.55 - z["dist"].max(1, keepdims=True)))
    out = np.zeros((n, b, 32), "f")
    names = [None] * 32

    def put(i, name, y, clip=16):
        names[i] = name
        if y.ndim == 1:
            y = y[:, None]
        out[:, : y.shape[1], i] = np.clip(y, -clip, clip)

    # Orthogonal to the four primary logits, with no access to transferred labels.
    shifted = np.stack([z["prior"], z["initial"]], -1)
    put(0, "admission", shifted[:, :, 0], 100)
    put(1, "order", shifted[:, :, 1], 100)
    put(2, "observed prior", z["record"] - 0.5 * (z["prior"] + z["leader"]))
    put(3, "biological", z["bio"])
    put(4, "biological guard", z["guard"])
    put(5, "pharmacology correction", z["measured"] * q)
    put(6, "source ratio", (z["front"] - z["initial"]) * q)
    put(7, "molecule", np.tanh(0.45 * z["drug"]))
    put(8, "novel biology", z["bio"] * conf)
    put(9, "chemistry", np.tanh(0.06 * z["chem"]))
    put(10, "rank agreement", (z["leaderpos"] < 10) & (z["priorpos"] < 10))
    put(11, "article front", art * (z["front"] - z["initial"]))
    put(12, "base", np.log1p(support[ids]))
    for j, nm in enumerate(
        (
            "purity",
            "risk",
            "switch",
            "active",
            "observed",
            "conditional",
            "other",
            "guard",
            "xe",
        )
    ):
        put(j + 13, nm, delta[nm], 5)
    put(22, "measured", z["measured"], 4.0)
    av = shifted[:, :32, 0]
    rv0 = shifted[:, :32, 1]
    put(23, "leader shift", z["leader"] - av, 4)
    put(24, "leader rerank", z["front"] - rv0, 4)
    put(25, "pharmacology", np.maximum(0, delta["risk"] * -1.0) * art)
    put(26, "source order", delta["switch"] * q)
    put(27, "source guard", delta["risk"] * art)
    put(28, "source leader", delta["leader"] * q)
    put(29, "remote", delta["observed"] * conf)
    put(30, "remote active", delta["active"] * conf)
    put(31, "article", delta["leader"] * art)
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite candidate design")
    return out


def contrasts(ids, z, graphs):
    n = len(ids)
    width = ids.shape[1]
    ptr = np.arange(n + 1, dtype="i4") * width
    q = np.arange(n)[:, None]
    u = np.maximum(ids, 0)
    valid = ids >= 0
    anchor = np.where(valid, z[:, :, 0], -100.0)
    active = expit(anchor)
    mass = softmax(0.86 * np.where(valid, z[:, :, 1], -100.0), 1)

    def emit(x):
        mt = csr_matrix((x.ravel(), u.ravel(), ptr), shape=(n, 2637))
        mt.eliminate_zeros()
        return mt

    active_m = emit(active)
    mass_m = emit(mass)
    for name in ("struct", "function"):
        W = graphs[name]

        def val(v, W=W):
            g = v @ W.T
            return np.asarray(
                g[np.broadcast_to(q, (n, width)).ravel(), u.ravel()]
            ).reshape(n, width)

        flow = np.log1p(48.0 * val(active_m))
        order = np.log1p(128.0 * val(mass_m))
        yield name + "_neighbours", flow
        yield name + "_front", order
        yield name + "_specificity", flow * np.tanh(anchor * 0.55 + 1.4)


def series_design(z, aug, ref, graph, probs, delta, graphs, kernel):
    with_history = "history_ids" in z
    ids = z["history_ids"] if with_history else z["ids"]
    base = (
        z["history_logits"]
        if with_history
        else np.stack([z["prior"], z["initial"]], -1)
    )
    n, b = aug.shape
    s = ids.shape[1]
    f = np.zeros((n, b, 32), "f")
    names = [""] * 32

    def put(k, key, values, limit=14.0):
        names[k] = key
        f[:, : values.shape[1], k] = np.clip(values, -limit, limit)

    src = z["src"][:, 2:3]
    lit = z["src"][:, 1:2]
    dist = z["dist"].max(1, keepdims=True)
    novel = expit(16.0 * (0.55 - dist))
    pad0 = pad(base, ids, b - s, 10, 0.0)
    put(0, "admit", pad0[:, :, 0], 100.0)
    put(1, "rank", pad0[:, :, 1], 100.0)
    put(2, "extra", np.broadcast_to(np.arange(b) >= s, aug.shape))
    mag = 45.0 if with_history else 420.0
    e = kernel.message(aug, ref, graph, probs["measure"], mass=mag, gate="sqrt")
    # Two laws of transfer. Conditional activity and co-measurement lead to different profiles.
    v = probs["risk"]
    d = kernel.message(aug, ref, graph, v, mass=mag, gate="full")
    a0 = kernel.message(
        aug,
        ref,
        graph,
        probs["active"] * probs["conditional"],
        mass=mag,
        gate="full",
        reliance=1.7,
    )
    a1 = kernel.message(aug, ref, graph, probs["component"], mass=mag, gate="full")
    for j in (0, 1):
        put(j + 3, "m" + str(j), e[:, :, j])
        put(j + 5, "depend" + str(j), e[:, :, j] * src)
        put(j + 7, "novel" + str(j), e[:, :, j] * novel)
        put(j + 9, "contrast" + str(j), a0[:, :, j] - e[:, :, j])
        put(j + 11, "risk" + str(j), d[:, :, j] - 0.21 * e[:, :, j])
        put(j + 13, "sim" + str(j), a1[:, :, j] - e[:, :, j])
    for k, key in enumerate(
        ["purity", "risk", "switch", "active", "observed", "other", "xe", "leader"]
    ):
        put(k + 15, key, delta[key])
    put(23, "response", z["history_response"] if with_history else z["measured"])
    put(24, "paper", lit * e[:, :, 1])
    put(25, "concentration", e[:, :, 1] ** 2 * 0.25)
    if graphs is not None:
        for j, (key, val) in enumerate(contrasts(ids, base, graphs)):
            put(26 + j, key, val)
    else:
        for j in range(26, 32):
            put(j, "off" + str(j), np.zeros((n, 1), "f"))
    f[aug < 0] = 0.0
    return f
