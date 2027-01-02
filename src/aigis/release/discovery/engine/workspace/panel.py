"""Use untruncated Established priorities and mask the full direct history.
Only eligible pairs enter the final ranking.
"""

from pathlib import Path
import sys, ctypes as ct, hashlib, json
import numpy as np
from paths24 import N, EVIDENCE, read, sha, put, mark
from bridge24 import Operators
from learn import forecast
import lightgbm as lgb
from threadpoolctl import threadpool_limits
from aigis import __version__
from paths24 import JOB
from cohorts import writezip
from learn import designs
from features import T
from ranking import protein

D = Path(__file__).resolve().parent
LOCAL = N / "live24"
DEST = LOCAL / "bank"


def read_json(p):
    return json.loads(p.read_bytes())


def load_bank():
    info = read_json(DEST / "receipt.json")
    assert info["tool"] == sha(D / "dice.cpp")
    for k, v in info["files"].items():
        assert sha(DEST / k) == v
    assert sha(LOCAL / "models/receipt.json") == info["models"]
    assert info["axis"] == sha(N / "reviewed24/catalogue.npz")
    assert info["manifest"] == sha(N / "reviewed24/operational/provenance.json")
    assert info["veto"] == sha(N / "reviewed24/operational/direct_2025.npz")
    with np.load(EVIDENCE / "established.npz") as f:
        z = {k: f[k] for k in f.files}
    assert z["cut"] == 2025 and z["hist_upper"].max() <= z["cut"]
    bank = np.load(DEST / "bank.npy", mmap_mode="r")
    assert bank.shape == (len(z["donors"]), 5, 256)
    return z, bank


def matrices(z, bank, query, *, lib=None):
    # Host-only untruncated nearest evidence. Exact intersections and stable ID ties.
    dll = ct.CDLL(str(DEST / "dice.dll")) if lib is None else lib
    dll.scan24.restype = ct.c_int
    dll.scan24.argtypes = [ct.c_int] * 2 + [ct.c_void_p] * 6
    q = np.ascontiguousarray(query, dtype="u1")
    ids = z["donors"]
    qc = np.unpackbits(q, axis=-1).sum(-1, dtype="u2")
    n = len(q)
    m = len(ids)
    count = z["popcount"]
    assert q.shape == (n, 5, 256) and bank.shape == (m, 5, 256) and count.shape == (m, 5)
    assert qc.dtype == count.dtype == np.dtype("u2") and min(qc[:, 0]) > 0
    where = np.searchsorted(ids, z["g"]).astype("i4")
    outside = z.get("deployment_rows", np.zeros(n, bool))
    assert np.array_equal(where == m, outside)
    assert np.array_equal(ids[where[~outside]], z["g"][~outside])
    where[outside] = -1  # scan24 compares j to this value, never indexes the donor store with it.
    sims = np.zeros((n, 2, m), "f")
    args = (q, bank, qc, count, where, sims)
    assert all(x.flags.c_contiguous for x in args)
    assert not dll.scan24(n, m, *(x.ctypes.data for x in args))
    normal = np.flatnonzero(~outside)
    assert (sims[normal, :, where[normal]] == -1).all()
    # The immutable fingerprint table can outlive a withdrawn donor's last signed record.
    served = np.zeros(m, bool)
    served[np.searchsorted(ids, z["hist_g"])] = True
    sims[:, :, ~served] = -1
    for i, excluded in z.get("excluded_groups", {}).items():
        assert outside[i]
        sims[i][:, np.isin(ids, excluded)] = -1
    out = dict(
        g=z["g"], i=z["i"], donors=ids, representatives=z["reps"], year=z["times"], overlap=np.ones(n, bool)
    )
    edge = np.searchsorted(ids, z["hist_g"])
    assert np.array_equal(ids[edge], z["hist_g"])
    for col, head, peak, weak, k in [(0, "wide", "peak", "weak", 512), (1, "r2", "r2peak", "r2weak", 500)]:
        raw = sims[:, col]
        ix = np.argsort(-raw, axis=1, kind="stable")[:, :k].copy().astype("i4")
        score = np.take_along_axis(raw, ix, 1)
        assert np.isfinite(score).all() and score.min() >= 0 and (ix != where[:, None]).all()
        for i, excluded in z.get("excluded_groups", {}).items():
            assert not np.isin(ids[ix[i]], excluded).any()
        # Independent regression check of all nearest neighbour scores.
        for i in range(n):
            dot = np.unpackbits(bank[ix[i]] & q[i], axis=-1).sum(-1)
            d = 2 * dot / np.maximum(count[ix[i]] + qc[i], 1)
            np.testing.assert_allclose(
                d.mean(1) if col == 0 else d[:, 0], score[i], rtol=2.0e-6, atol=1.0e-7
            )
        out[head + "_id"] = ix
        out[head + "_sim"] = score
        for sign, name in ((1, peak), (0, weak)):
            hit = z["hist_y"] == sign
            p = edge[hit]
            t = z["hist_t"][hit]
            arr = np.zeros((n, T), "f")
            for i in range(n):
                np.maximum.at(arr[i], t, raw[i, p])
            out[name] = arr
    return out


def heads(frame):
    models = read_json(LOCAL / "models/receipt.json")["heads"]
    base = {}
    for k, record in models.items():
        p = LOCAL / "models" / k
        assert sha(p / "fit.json") == record["file"] and sha(p / "model.txt") == record["model"]
        spec = read_json(p / "fit.json")["cfg"]
        assert spec == designs()[k] and spec["mode"] == "full"
        model = lgb.Booster(model_file=str(p / "model.txt"))
        base[k] = forecast(model, frame, spec, "protein")
    return base


def process(path):
    mark("Loading signed inputs")
    z, bank = load_bank()
    all_rows = [r for r in read_json(path / "identity.json") if "g" in r]
    if not all_rows:
        return
    root = path / "ordinary"
    rd = read_json(root / "complete.json")
    assert rd["implementation"] == sha(D.parent / "existing.py") and rd["release"] == __version__
    assert rd["input_sha256"] == sha(path / "panel.tsv")
    assert len(rd["blocks"]) == 1 and rd["rows"] == len(all_rows)
    p = root / rd["blocks"][0]["file"]
    assert sha(p) == rd["blocks"][0]["sha256"]
    raw = read(
        p,
        "axis",
        "accession",
        "fp",
        "query_id",
        "initial",
        "history_clear",
        "training_clear",
        "gallery_clear",
        "calibration_clear",
        "unmodified",
    )
    cat = read(N / "reviewed24/catalogue.npz", "legacy_acc", "legacy_seq_group", "t", "acc", "seq_group")
    assert np.array_equal(raw["axis"], z["eligible"]) and np.array_equal(
        cat["legacy_acc"][z["eligible"]], raw["accession"]
    )
    assert list(raw["query_id"]) == ["discovery" + str(r["slot"]) for r in all_rows]
    accepted = {}
    ordinary = {}
    loci = []
    for i, r in enumerate(all_rows):
        assert hashlib.sha256(raw["fp"][i]).hexdigest() == r["fp"]
        mask = r["mask"]
        expected = np.flatnonzero(np.isin(cat["legacy_seq_group"], mask["seq"]))
        assert np.array_equal(expected, mask["t"])
        assert np.array_equal(np.flatnonzero(np.isin(cat["seq_group"], mask["seq"])), mask["row"])
        slots = raw["initial"][i]
        ordinary[str(r["slot"])] = dict(
            targets=cat["legacy_acc"][slots].tolist(),
            prior=np.isin(slots, expected).tolist(),
            withheld=not bool(raw["unmodified"][i]),
            guards=[
                k for k in ["history", "training", "gallery", "calibration"] if not raw[k + "_clear"][i]
            ],
            blocked=len(mask["established_t"]),
        )
        if r["identity"]["same_parent_active"]:
            assert (cat["t"][np.asarray(mask["active"], "i4")] >= 0).any()
            if r["g"] not in accepted:
                accepted[r["g"]] = i
                loci.append(i)
            elif r["fp"] != all_rows[accepted[r["g"]]]["fp"]:
                raise ValueError("Use one parent fingerprint per historical identity.")
    put(path / "overall.json", ordinary)
    # Both coverages retain the Agreement comparison and both exclusion checks.
    # The full-proteome ranker needs neither Established additional-target model.
    if read_json(path / "request.json").get("coverage") == "reviewed":
        return
    from workspace.weak import fallback

    fallback(path, z, bank, raw, cat, all_rows, matrices)
    if not loci:
        return
    # One calculation per distinct transitive group. Repeat the output only
    # for identical fingerprints. The order of inputs cannot change a result.
    ix = np.asarray(loci, "i4")
    order = np.argsort([all_rows[i]["g"] for i in ix])
    ix = ix[order]
    group = np.asarray([all_rows[i]["g"] for i in ix], "i4")
    n = len(group)
    p = np.zeros((n, T), bool)
    w = p.copy()
    blocked = p.copy()
    from workspace import deployment

    selected = [all_rows[i] for i in ix]
    reps, outside = deployment.positions(z, selected)
    for k, i in enumerate(ix):
        row = all_rows[i]
        mask = row["mask"]
        blocked[k, mask["t"]] = True
        if outside[k]:
            y = np.array([v["y"] for v in row["profile"]], "i1")
            t = np.array([v["t"] for v in row["profile"]], "i4")
        else:
            lo, hi = np.searchsorted(z["hist_g"], [row["g"], row["g"] + 1])
            y = z["hist_y"][lo:hi]
            t = z["hist_t"][lo:hi]
        p[k, t[y == 1]] = True
        w[k, t[y == 0]] = True
        for active, name in [(p, "active"), (w, "weak")]:
            query = cat["t"][np.asarray(mask[name], dtype="i4")]
            np.testing.assert_equal(np.flatnonzero(active[k]), np.sort(query[query >= 0]))
    assert p.any(1).all() and not ((p | w) & ~blocked).any() and not (p & w).any()
    z.update(g=group, i=reps, deployment_rows=outside, blocked=blocked, prior_active=p, prior_weak=w,
             excluded_groups=deployment.hidden_donors(selected))
    mark("Self-excluded molecular neighbours", len(z["donors"]), len(group))
    m = matrices(z, bank, raw["fp"][ix])
    del bank
    mark("Computing target relationships")
    with threadpool_limits(limits=1, user_api="blas"):
        op = Operators(z)
        from workspace.fusion import evaluate, priorities, blend, query_values
        from bridge24 import chemistry, Live
        from frames import assemble
        from engine import priority

        # Generate the identical 256 candidates as at training. In parallel,
        # rank every eligible protein, with no measurements in the search space.
        e = z["eligible"]
        mask = blocked[:, e]
        chemical = chemistry(z, m)
        graph, signed = op.operate(z)
        proposals, _ = priority(z, chemical, graph, signed)
        columns = proposals["protein"]
        assert (columns >= 0).all() and columns.shape == (n, 256)
        assert not np.take_along_axis(mask, columns, 1).any()
        # Placeholders exist only in the rectangular address map. A vetoed
        # protein has no computed feature row and no rank in the output.
        slots = np.arange(len(e), dtype="i2")[None, :]
        address = np.where(mask, (~mask).argmax(1)[:, None], slots).astype("i2")
        query_history, summaries = deployment.query_inputs(z, selected)
        ids, features = assemble(
            z,
            chemical,
            graph,
            signed,
            targets=summaries, orders_override={"chem": columns, "protein": address},
            use_shuffle=False,
        )
        assert len(ids["row"]) == np.count_nonzero(~mask)
        assert np.all(~mask[ids["row"], ids["col"]])
        frame = Live(ids, features)
        del op, chemical, graph, signed
    mark("Scoring", len(group), "queries over the full eligible Established axis")
    wide = {k: np.where(mask, -np.inf, y) for k, y in heads(frame).items()}
    logits = {k: np.take_along_axis(y, columns, 1) for k, y in wide.items()}
    model_root = LOCAL / "export/2023"
    neural = evaluate(model_root, z, query_values(query_history, raw["fp"][ix]))
    final, parts = blend(z, logits, columns, wide, m["peak"][:, e], neural)
    from yearly24 import predict as annual

    pre_annual = final
    final, corrections = annual.corrections(z, frame, columns, pre_annual, parts, query_history=query_history)
    parts.update(pre_annual=pre_annual, **corrections)
    assert np.array_equal(np.isfinite(final), ~mask)
    # Preserve all raw projections locally. Fields for display are gathered
    # only after selection by the fused priority with the historical tie rule.
    scores_path = path / "all_scores.npz"
    writezip(
        scores_path, g=group, eligible=e, direct=mask, internal=final, columns=columns, **wide, **parts
    )
    from workspace import source_guard
    # The stored unchecked matrix is private QA evidence, never a public export.
    final, parts, withheld, policy = source_guard.adjust(z, frame, final, parts)
    x = priorities(source_guard.select(z, withheld), final, 256)
    extra = {}
    panel = read_json(path / "request.json").get("panel")
    if panel:
        from workspace.join import update
        from ranking import ties

        chosen, extra = update(
            path,
            panel,
            [all_rows[i] for i in ix],
            raw["fp"][ix],
            final,
            mask,
            cat["legacy_acc"][e],
            ties(z),
            withheld,
        )
        assert np.array_equal(
            np.take_along_axis(extra["baseline_rank"], x, 1), np.broadcast_to(np.arange(1, 257), x.shape)
        )
        x = np.concatenate([x, chosen], 1)
    t = e[x].astype("i4")

    def gather_ranked(a):
        return np.take_along_axis(a, x, 1)

    assert not np.take_along_axis(blocked, t, 1).any() and t.shape == (n, 266 if panel else 256)
    assert (np.diff(np.sort(t[:, :256], axis=1), axis=1) > 0).all()
    if panel:
        assert (np.diff(np.sort(t[:, 256:], axis=1), axis=1) > 0).all()
    values = {
        k: gather_ranked(frame.get(k, "protein"))
        for k in [
            "c_all_peak",
            "c_all_weak",
            "c_all_r2peak",
            "p_co_peak",
            "p_link_conditional",
            "g_nbi",
            "g_signed_density",
            "b_max_seq",
            "b_max_structure",
            "b_max_family",
            "b_max_esm",
            "b_max_pocket",
            "b_max_physical",
            "b_max_mf",
            "b_max_pathway",
            "c_target_pop",
            "c_target_weak_n",
        ]
    }
    values.update({k: gather_ranked(v) for k, v in {**parts, **extra}.items()})
    for tag in ["seq", "structure", "family", "pocket", "esm", "physical", "mf", "pathway"]:
        mat = protein(tag)
        a = np.zeros(t.shape, "i4") - 1
        for k, row in enumerate(p):
            active = np.flatnonzero(row)
            rel = mat[active][:, t[k]].toarray()
            key = rel.argmax(0)
            val = rel.max(0)
            np.testing.assert_allclose(val, values["b_max_" + tag][k])
            a[k, val > 0] = active[key[val > 0]]
        values["anchor_" + tag] = a
    # The nearest active and weak witnesses by the exact multi-view kernel.
    for sign, name in ((1, "active"), (0, "weak")):
        donors = np.full(t.shape, -1, "i4")
        weight = np.zeros(t.shape, "f")
        doc = np.full(t.shape, -1, "i4")
        year = doc.copy()
        for k, g in enumerate(group):
            candidates = m["donors"][m["wide_id"][k]]
            loc = np.searchsorted(z["hist_g"], candidates)
            end = np.searchsorted(z["hist_g"], candidates + 1)
            assert np.all(candidates != g)
            indexes = np.concatenate([np.arange(i, j) for i, j in zip(loc, end)])
            eligible = indexes[z["hist_y"][indexes] == sign]
            inv, select = np.unique(z["hist_t"][eligible], return_index=True)
            selected = eligible[select]
            js = np.searchsorted(inv, t[k])
            valid = js < len(inv)
            valid[valid] &= inv[js[valid]] == t[k, valid]
            edge = selected[js[valid]]
            donors[k, valid] = z["hist_g"][edge]
            year[k, valid] = z["hist_year"][edge]
            doc[k, valid] = z["hist_doc"][edge]
            index = {int(v): j for j, v in enumerate(candidates)}
            weight[k, valid] = [m["wide_sim"][k, index[int(j)]] for j in donors[k, valid]]
            assert np.allclose(
                weight[k, valid], values["c_all_" + ("peak" if sign else "weak")][k, valid], atol=1.0e-6
            )
        values["donor_" + name] = donors
        values["similarity_" + name] = weight
        values["doc_" + name] = doc
        values["year_" + name] = year
    target = path / "established.npz"
    writezip(
        target,
        g=group,
        t=t,
        blocked=blocked,
        **values,
        priority=gather_ranked(final),
        nearest=m["wide_sim"][:, 0],
        nominees=(~mask & ~withheld).sum(1),
        source_withheld=withheld.sum(1),
        source_adjusted=gather_ranked(policy),
    )
    put(
        path / "established.json",
        dict(
            bank=sha(DEST / "receipt.json"),
            sha=sha(target),
            source=sha(Path(__file__)),
            groups=n,
            all_scores=sha(scores_path),
            cpu=sha(model_root / "checks.json"),
            policy="annual_selective",
            previous="promote_dark",
            annual_ready=sha(annual.ROOT / "ready.json"),
            annual_module=sha(annual.SELF),
            annual_policy=sha(annual.policy.__file__),
            inference=sha(D / "fusion.py"),
            models=sha(LOCAL / "models/receipt.json"),
            code={
                x: sha(D.parent / x)
                for x in [
                    "bridge24.py",
                    "learn.py",
                    "ranking.py",
                    "features.py",
                    "frames.py",
                    "combine24.py",
                    "engine.py",
                ]
            },
        ),
    )
    mark("READY", n)


if __name__ == "__main__":
    path = Path(sys.argv[1]).resolve(strict=True)
    assert path == JOB
    process(path)
