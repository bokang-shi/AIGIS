"""Build the 64 candidates and all three-head ranker features from aligned inputs.

The four molecular experts supply sparse logits. The caller also supplies
training-only molecular indices, full-catalogue votes and optional measured
active/weak measurements. No future or query annotations are accepted.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import diags
from scipy.special import softmax

L = 64


def norm(a):
    return a / np.maximum(a.sum(1, keepdims=True), 1e-12)


def top(a, k=L):
    j = np.argpartition(-a, k - 1, axis=1)[:, :k]
    rows = np.arange(len(a))[:, None]
    return j[rows, np.argsort(-a[rows, j], axis=1, kind="stable")]


def pack_catalogue(x, counts):
    """Select the strongest 256 targets from all 16 per-target ligand statistics."""
    if x.ndim != 3 or x.shape[1] != len(counts) or x.shape[2] != 16 or len(counts) < 256:
        raise ValueError("Expected all target-level ligand fields.")
    cnt = np.asarray(counts)
    penalty = (cnt + 0.5)[None, :]

    def rescale(x):
        return x / np.maximum(1e-15, x.max(1, keepdims=True))

    peak = x[:, :, 0]
    morgan = x[:, :, 2]
    p0 = rescale((peak**18) / penalty**0.17)
    p1 = rescale((x[:, :, 9] + x[:, :, 8] ** 0.5) / penalty**0.43)
    p2 = rescale((x[:, :, 4] ** 18) / penalty**0.29)
    p3 = rescale((morgan**12) / penalty**0.27)
    p4 = rescale(x[:, :, 6] / penalty**0.67)
    p5 = rescale(x[:, :, 14] / penalty**0.63)
    prior = 0.28 * p0 + 0.20 * p1 + 0.16 * p2 + 0.16 * p3 + 0.11 * p4 + 0.09 * p5
    # Preserve enough low-mass rare candidates to support later pooling.
    loc = np.argpartition(-prior, 255, axis=1)[:, :256]
    row = np.arange(len(loc))[:, None]
    loc = loc[row, np.argsort(-prior[row, loc], axis=1, kind="stable")]
    return {"loc": loc.astype("i2"), "x": x[row, loc], "score": prior[row, loc]}


def witness_norm(x):
    return x / np.maximum(x.sum(1, keepdims=True), 1.0e-15)


def common(x, y):
    # Per-query intersection, without comparing ligands belonging to different queries.
    return (x[:, :, None] == y[:, None, :]).any(2)


def view_routes(driver, nears, loaded):
    out = {}
    scores = {}
    context = {}
    for name, z in loaded.items():
        x = z["all_i"]
        sim = z["all"].clip(0.0, 1.0)
        valid = z["valid"]
        present = common(x, nears["all"]["index"])
        other = "graph" if name == "text" else "text"
        shared = common(x, loaded[other]["all_i"]) & loaded[other]["valid"][:, None]
        a = driver.votes(
            x,
            sim,
            name,
            [
                ("broad", 17.0, -0.2, ""),
                ("sharp", 41.0, -0.37, ""),
                ("mass", 13.0, -0.65, ""),
                ("rare", 19.0, -0.5, "rare"),
                ("single", 15.0, -0.7, "single"),
            ],
        )
        a.update(
            driver.votes(
                z["panel_i"],
                z["panel"].clip(0.0, 1.0),
                name + "_dens",
                [("vote", 22.0, -0.36, "")],
            )
        )
        for key, mask in [
            ("new", ~present),
            ("same", present),
            ("independent", shared & ~present),
        ]:
            weight = np.exp(18.0 * (sim - sim[:, 0, None])) * mask / (driver.degree[x] ** 0.5)
            perrow = driver.Y[x.ravel()]
            m = len(x)
            k = x.shape[1]
            coo = perrow.tocoo()
            mass = (
                np.bincount(
                    (coo.row // k) * driver.Y.shape[1] + coo.col,
                    weights=weight.ravel()[coo.row],
                    minlength=m * driver.Y.shape[1],
                )
                .astype("f")
                .reshape(m, -1)
            )
            a[name + "_" + key] = mass
        for k, v in a.items():
            v[~valid] = 0.0
        context.update(
            {
                name + "_overlap": present[:, :32].mean(1) * valid,
                name + "_mutual": shared[:, :32].mean(1) * valid,
                name + "_orthogonal": (~present[:, :32] & shared[:, :32]).mean(1) * valid,
                name + "_first": sim[:, 0] * valid,
                name + "_persistence": (sim[:, 0] - sim[:, 31]) * valid,
                name + "_measured": np.log1p(driver.degree[x[:, 0]]) * valid,
            }
        )
        scores[name + "_scan"] = (
            0.35 * witness_norm(a[name + "_broad"])
            + 0.32 * witness_norm(a[name + "_sharp"])
            + 0.18 * witness_norm(a[name + "_mass"])
            + 0.15 * witness_norm(a[name + "_dens_vote"])
        )
        out.update(a)
    return scores, out, context


def evidence(Y, index, sim, temperature, power, degree, tot):
    c = Y[index.ravel()]
    d = np.diff(c.indptr)
    q = np.repeat(np.arange(len(d)), d)
    r = q // index.shape[1]
    loc = r * Y.shape[1] + c.indices
    w = np.exp(temperature * (sim.ravel()[q] - sim[r, 0])) * (
        degree[index.ravel()[q]] + 1.0
    ) ** (-power)
    values = np.bincount(loc, w, minlength=tot).astype("f").reshape(len(index), -1)
    peak = np.zeros_like(values)
    np.maximum.at(peak.ravel(), loc, sim.ravel()[q])
    return values, peak


def dose_routes(pair, near):
    Y, W = pair
    d = np.diff(Y.indptr)
    tot = len(near["index"]) * Y.shape[1]
    grades = {}
    for label, ix, x in (
        ("joint", near["index"], near["sim"]),
        ("morgan", near["other"], near["simother"]),
    ):
        core, peak = evidence(Y, ix, x, 18.0, 0.48, d, tot)
        raw, _ = evidence(Y, ix, x, 28.0, 0.04, d, tot)
        weak, wpk = evidence(W, ix, x, 18.0, 0.48, d, tot)
        ratio = core / (core + weak + 0.025)
        grades.update(
            {
                f"w_{label}_{k}": v
                for k, v in {
                    "core": core,
                    "peak": peak,
                    "raw": raw,
                    "weak": weak,
                    "weakpeak": wpk,
                    "contrast": peak - wpk,
                    "ratio": ratio,
                }.items()
            }
        )
    active = (
        0.5 * norm(grades["w_joint_core"])
        + 0.25 * norm(grades["w_joint_raw"])
        + 0.25 * norm(grades["w_morgan_core"])
    )
    corrected = norm(active * (0.52 + 0.48 * grades["w_joint_ratio"]))
    return {"w_active": active, "w_corrected": corrected}, grades


def flatmean(y, d, c):
    return np.asarray(y.T @ np.asarray(d, dtype="f")).ravel() / np.maximum(c, 1.0)


class Driver:
    def __init__(self, Y, mapper=None, relationships=None):
        """Supply a CSR active indicator, compact protein lookup and aligned relationship matrices."""
        if Y.shape[0] == 0 or (np.diff(Y.indptr) == 0).any() or (Y.data != 1).any():
            raise ValueError("Reference molecules must have at least one recorded target.")
        self.degree = np.diff(Y.indptr).astype("f")
        self.count = t = np.asarray(Y.sum(0)).ravel().astype("f")
        w = (self.degree + 0.5) ** (-0.75)
        G = Y.T @ (diags(w) @ Y)
        self.mass = G.diagonal().copy()
        G.setdiag(0.0)
        G.eliminate_zeros()
        G.sort_indices()
        self.graph = G.tocsr()
        self.Y = Y
        self.prior = {
            "logfreq": np.log1p(t),
            "loc_unique": flatmean(Y, self.degree == 1, t),
            "logdegree": np.log1p(np.diff(self.graph.indptr)),
            "profile": flatmean(Y, self.degree >= 5, t),
            "logmass": np.log1p(self.mass),
            "megapanel": flatmean(Y, self.degree > 20, t),
        }
        if relationships:
            self.mapper = np.asarray(mapper, dtype="i4")
            self.bio = relationships
            if self.mapper.shape != (Y.shape[1],) or any(
                np.any(np.diag(matrix)) for matrix in self.bio.values()
            ):
                raise ValueError(
                    "Expected one lookup per target and zero diagonal relationships."
                )
            self.prior["human"] = (self.mapper >= 0).astype("f")
        else:
            self.bio = {}

    def donor(self, v, j):
        # Lookup up to 12 distinct donor targets. The diagonal is always zero.
        c = j[:, :, None]
        d = top(v, 12)[:, None, :]
        row = np.arange(len(j))[:, None, None]
        weight = v[row, d]
        weight = weight / np.maximum(
            weight.sum(2, keepdims=True) - np.where(c == d, weight, 0).sum(2, keepdims=True),
            1.0e-8,
        )
        out = {}
        g = np.asarray(
            self.graph[
                np.broadcast_to(c, (len(j), j.shape[1], 12)).ravel(),
                np.broadcast_to(d, (len(j), j.shape[1], 12)).ravel(),
            ]
        ).reshape(weight.shape)
        p = g / (self.mass[d] + 0.1)
        q = g / (self.mass[c] + 0.1)
        for key, x in [("cotest", p), ("revtest", q), ("cosine", np.sqrt(p * q))]:
            out[f"{key}_max"] = x.max(2)
            out[f"{key}_mix"] = (x * weight).sum(2)
        if self.bio:
            u = self.mapper[c]
            z = self.mapper[d]
            enabled = (u >= 0) & (z >= 0) & (c != d)
            out["related_donors"] = enabled.sum(2)
            for key, x in self.bio.items():
                vals = np.where(enabled, x[u, z], 0.0)
                out[key + "_mx"] = np.maximum(0, vals).max(2)
                out[key + "_blend"] = (vals * weight).sum(2)
        return out

    def votes(self, idx, sim, label, options):
        n = len(idx)
        t = len(self.count)
        Y = self.Y[idx.ravel()]
        support = np.diff(Y.indptr)
        p = np.repeat(np.arange(len(support)), support)
        q = p // idx.shape[1]
        a = q * t + Y.indices
        strength = sim.ravel()[p]
        deg = support[p].astype("f")

        def add(w):
            return np.bincount(a, w, minlength=n * t).astype("f").reshape(n, t)

        peak = np.zeros((n, t), "f")
        np.maximum.at(peak.ravel(), a, strength)
        out = {label + "_peak": peak}
        for tag, sig, alpha, attr in options:
            mass = np.exp(sig * (strength - sim[q, 0])) * np.power(deg, alpha)
            if attr == "common":
                mass *= deg >= 4
            if attr == "light":
                mass *= deg <= 2
            if attr == "single":
                mass *= deg == 1
            if attr == "ordered":
                mass /= (1 + p % idx.shape[1]) ** 0.65
            if attr == "rare":
                mass *= self.count[Y.indices] ** (-0.3)
            if attr == "exact":
                mass *= strength > 0.995
            out[label + "_" + tag] = add(mass)
        return out

    def localized(self, near):
        a = near["all"]
        b = near["multi5"]
        c = near["rare70"]
        out = self.votes(
            a["index"],
            a["sim"],
            "joint",
            [
                ("core", 20.0, -0.5, ""),
                ("all", 21.0, 0.0, ""),
                ("hot", 45.0, -0.25, ""),
                ("soft", 9.0, -0.5, ""),
                ("tail", 20.0, -0.5, "rare"),
                ("specific", 17.0, -0.80, "light"),
                ("panel", 17.0, -0.45, "common"),
                ("first", 15.0, -0.55, "ordered"),
                ("equal", 10.0, 0.0, "exact"),
            ],
        )
        out.update(
            self.votes(
                a["other"][:, 0],
                a["simother"][:, 0],
                "morgan",
                [("core", 14.0, -0.5, ""), ("all", 25.0, 0.0, ""), ("soft", 7.0, -0.6, "")],
            )
        )
        out.update(
            self.votes(
                b["index"],
                b["sim"],
                "many",
                [
                    ("core", 20.0, -0.44, ""),
                    ("all", 28.0, 0.0, ""),
                    ("soft", 10.0, -0.6, ""),
                    ("hot", 49.0, -0.35, ""),
                ],
            )
        )
        out.update(
            self.votes(
                c["index"],
                c["sim"],
                "rare",
                [("core", 20.0, -0.44, ""), ("all", 27.0, 0.0, ""), ("soft", 10.0, -0.72, "")],
            )
        )
        # Retain complementary single-fingerprint evidence on the two selective panels.
        for branch, z in [("many", b), ("rare", c)]:
            for j in range(z["other"].shape[1]):
                out.update(
                    self.votes(
                        z["other"][:, j],
                        z["simother"][:, j],
                        branch + str(j),
                        [("solo", 16.0, -0.45, "")],
                    )
                )
        return out


def sources(model, nt):
    vals = {}
    n = len(next(iter(model.values()))["loc"])
    row = np.arange(n)[:, None]
    for key, z in model.items():
        q = z["loc"]
        x = z["score"]
        vals[key] = np.zeros((n, nt), "f")
        vals[key][row, q] = softmax(x, 1)
    return vals


def lexical(r):
    return np.log(np.maximum(1e-12, r))


def cat_score(catalog, driver):
    a = catalog["loc"]
    p = np.zeros((len(a), len(driver.count)), "f")
    p[np.arange(len(a))[:, None], a] = norm(catalog["score"])
    return p


def cat_features(catalog, driver, j):
    ix = catalog["loc"]
    s = catalog["x"]
    row = np.arange(len(j))[:, None]
    pos = np.full((len(j), len(driver.count)), 256, "i2")
    pos[row, ix] = np.arange(ix.shape[1], dtype="i2")
    k = pos[row, j]
    present = k < 256
    x = s[row, k.clip(max=255)].copy()
    x[~present, :] = 0.0
    out = {"target_rank": k, "target_absent": (~present).astype("f")}
    cnt = driver.count[j] + 1.0
    for i, name in enumerate(
        [
            "peak",
            "second",
            "ecfp",
            "rest",
            "broad",
            "narrow",
            "soft",
            "mid",
            "hot",
            "fair",
            "fairsoft",
            "many",
            "degree",
            "lead",
            "morgansoft",
            "morganhot",
        ]
    ):
        if i == 13:
            continue
        u = x[:, :, i]
        out["target_" + name] = u
        if i in (0, 2, 4, 6, 7, 9, 14):
            out["target_" + name + "_max"] = s[:, :, i].max(1)[:, None]
            out["target_" + name + "_lift"] = u / np.maximum(
                s[:, :, i].max(1, keepdims=True), 1.0e-12
            )
            if i >= 6:
                out["target_" + name + "_per"] = u / cnt
    out.update(
        target_density=x[:, :, 7] / np.maximum(x[:, :, 0] ** 16, 1.0e-12),
        target_nearestgap=x[:, :, 0] - x[:, :, 1],
        target_broadgap=x[:, :, 4] - x[:, :, 5],
        target_homogeneity=x[:, :, 9] / np.maximum(x[:, :, 7], 1.0e-12),
        target_panelratio=x[:, :, 11] / np.maximum(x[:, :, 7], 1.0e-12),
        target_orthogonal=x[:, :, 2] - x[:, :, 3],
    )
    # Breadth of target agreement among the leading witnesses, excluding the target itself.
    lead = x[:, :, 13]
    active = s[:, :12, 13]
    mask = (
        (lead[:, :, None] > 0)
        & (lead[:, :, None] == active[:, None, :])
        & (j[:, :, None] != ix[:, None, :12])
    )
    out["target_shared1"] = mask[:, :, 0].astype("f")
    out["target_sharedcount"] = mask.sum(2)
    out["target_share"] = np.sum(mask * catalog["score"][:, None, :12], axis=2)
    return out


def collect(driver, nears, model, required=None, k=L, catalog=None, witness=None, wide=None):
    nn = sources(model, len(driver.count))
    v = driver.localized(nears)
    p = 0.5 * nn["base"] + 0.5 * nn["refwide"]
    second = 0.5 * nn["set"] + 0.5 * nn["wide"]
    core = (
        0.18 * norm(v["joint_core"])
        + 0.19 * norm(v["joint_hot"])
        + 0.22 * norm(v["joint_first"])
        + 0.19 * norm(v["morgan_core"])
        + 0.12 * norm(v["joint_all"])
        + 0.1 * norm(v["joint_peak"] ** 15)
    )
    panel = (
        0.28 * norm(v["many_core"])
        + 0.28 * norm(v["many_hot"])
        + 0.24 * norm(v["many_all"])
        + 0.2 * norm(v["many_peak"] ** 16)
    )
    sparse = (
        0.50 * norm(v["rare_core"])
        + 0.25 * norm(v["joint_tail"])
        + 0.25 * norm(v["rare_peak"] ** 16)
    )
    prior = 0.255 * p + 0.28 * second + 0.35 * core + 0.072 * panel + 0.043 * sparse
    proposals = {
        "parent": p,
        "setonly": second,
        "locals": core,
        "profile": panel,
        "fusion": prior,
    }
    if len(nn) > 4:
        extra = sum(
            x for key, x in nn.items() if key not in ("base", "refwide", "set", "wide")
        ) / (len(nn) - 4)
        proposals["extra"] = extra
        prior = 0.77 * prior + 0.23 * extra
    if catalog is not None:
        target = cat_score(catalog, driver)
        proposals["targetwide"] = target
        prior = 0.86 * prior + 0.14 * target
        proposals["catalogue"] = prior
    if witness is not None:
        paths, a, extra_ctx = view_routes(driver, nears, witness)
        v.update(a)
        proposals.update(paths)
        prior = 0.81 * prior + 0.115 * paths["graph_scan"] + 0.075 * paths["text_scan"]
        proposals["spectrum"] = prior
    if wide is not None:
        extra_wide, mass = dose_routes(*wide)
        proposals.update(extra_wide)
        v.update(mass)
        prior = 0.79 * prior + 0.21 * extra_wide["w_corrected"]
        prior[:, driver.count == 0] = 0.0
        proposals["plus34"] = prior
    j = top(prior, k) if required is None else required
    assert (driver.count[j] > 0).all()
    row = np.arange(len(j))[:, None]
    f = {}

    def put(key, val):
        if val.ndim == 1:
            val = val[:, None]
        f[key] = np.broadcast_to(val, j.shape)

    def create(key, x):
        cell = x[row, j]
        sq = x.sum(1)
        put(key, cell)
        put(key + "_rel", cell / np.maximum(x.max(1, keepdims=True), 1e-12))
        put(key + "_hits", (x > 0).sum(1))
        put(key + "_amount", np.log1p(sq))

    if witness is not None:
        for key, x in extra_ctx.items():
            put(key, x)
    if wide is not None:
        support = wide[1]
        for suffix, raw in [("joint", support["sim"]), ("morgan", support["simother"])]:
            put("w_" + suffix + "_first", raw[:, 0])
            put("w_" + suffix + "_gap", raw[:, 0] - raw[:, 5])
            put(
                "w_" + suffix + "_advantage",
                raw[:, 0]
                - nears["all"]["sim" if suffix == "joint" else "simother"].reshape(len(j), -1)[
                    :, 0
                ],
            )
        for name, x in v.items():
            if "w_" in name and "weakpeak" in name:
                put(name + "_opposition", x[row, j] - v["joint_peak"][row, j])
    for key, x in driver.prior.items():
        put(key, x[j])
    for key, x in v.items():
        if key.startswith(("rare", "many")) and key[4].isdigit() or key.endswith("_contrast"):
            put(key, x[row, j])
        else:
            create(key, x)
    for key, x in nn.items():
        z = model[key]
        peak = z["score"][:, 0, None]
        put(key + "_prob", x[row, j])
        put(key + "_softgap", lexical(x[row, j]) - lexical(x.max(1, keepdims=True)))
        put(key + "_entropy", (-lexical(x) * x).sum(1))
        rank = np.full(x.shape, 257, "i2")
        rank[row, z["loc"]] = np.arange(1, z["loc"].shape[1] + 1)
        put(key + "_rank", rank[row, j])
        put(key + "_spread", peak - z["score"][:, 9, None])
        put(key + "_firstgap", peak - z["score"][:, 1, None])
    for key, x in proposals.items():
        put(key + "_vote", x[row, j])
    put("neural_setshift", lexical(second[row, j]) - lexical(p[row, j]))
    put("retrieval_delta", lexical(core[row, j]) - lexical(p[row, j]))
    put("profile_delta", lexical(panel[row, j]) - lexical(core[row, j]))
    for key, x in nears.items():
        top0 = x["sim"][:, 0]
        put(key + "_jointmax", top0)
        put(key + "_ambiguous", x["sim"][:, 0] - x["sim"][:, 4])
        put(key + "_density", x["sim"][:, 0] - x["sim"][:, -1])
        d = driver.degree[x["index"][:, :20]]
        put(key + "_source1", np.log1p(d[:, 0]))
        put(key + "_source_mean", np.log1p(d).mean(1))
        put(key + "_fraction", np.mean(d >= 5, axis=1))
        put(key + "_lead_max", np.log1p(d.max(1)))
    if catalog is not None:
        for key, x in cat_features(catalog, driver, j).items():
            put(key, x)
    for key, x in driver.donor(prior, j).items():
        put(key, x)
    x = np.stack(list(f.values()), axis=-1, dtype="f")
    assert np.all(np.isfinite(x))
    return (
        j.astype("i2"),
        x,
        list(f),
        {key: top(xx, 10).astype("i2") for key, xx in proposals.items()},
    )


COLUMNS = [
    "logfreq",
    "loc_unique",
    "logdegree",
    "profile",
    "logmass",
    "megapanel",
    "human",
    "base_prob",
    "base_softgap",
    "base_entropy",
    "base_rank",
    "base_firstgap",
    "refwide_prob",
    "refwide_softgap",
    "refwide_rank",
    "set_prob",
    "set_softgap",
    "set_entropy",
    "set_rank",
    "set_spread",
    "set_firstgap",
    "wide_prob",
    "wide_softgap",
    "wide_rank",
    "parent_vote",
    "setonly_vote",
    "locals_vote",
    "profile_vote",
    "fusion_vote",
    "targetwide_vote",
    "catalogue_vote",
    "graph_scan_vote",
    "text_scan_vote",
    "spectrum_vote",
    "neural_setshift",
    "retrieval_delta",
    "profile_delta",
    "all_jointmax",
    "all_ambiguous",
    "all_density",
    "all_source1",
    "all_source_mean",
    "all_fraction",
    "all_lead_max",
    "multi5_jointmax",
    "multi5_ambiguous",
    "multi5_density",
    "multi5_source1",
    "multi5_source_mean",
    "multi5_fraction",
    "multi5_lead_max",
    "target_rank",
    "target_peak",
    "target_peak_max",
    "target_peak_lift",
    "target_second",
    "target_ecfp",
    "target_ecfp_max",
    "target_broad",
    "target_narrow",
    "target_mid",
    "target_mid_lift",
    "target_mid_per",
    "target_hot",
    "target_fair",
    "target_many",
    "target_degree",
    "target_density",
    "target_nearestgap",
    "target_homogeneity",
    "target_panelratio",
    "target_sharedcount",
    "target_share",
    "cotest_max",
    "cotest_mix",
    "revtest_max",
    "revtest_mix",
    "cosine_max",
    "cosine_mix",
    "related_donors",
    "seq_mx",
    "seq_blend",
    "family_mx",
    "family_blend",
    "mf_mx",
    "mf_blend",
    "esm_mx",
    "esm_blend",
]
