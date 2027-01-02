"""Weak-only Established route. The neural query receives no measured signs.
Exclude all historical targets and the same compound from molecular neighbours.
"""

from pathlib import Path
import json
import numpy as np
from paths24 import N, sha, put, mark

HERE = Path(__file__).resolve().parent
LOCAL = N / "live24"
R = LOCAL / "weak/models"
BASE = LOCAL / "export/2023"


def read(p):
    return json.loads(p.read_bytes())


def rows_for(rows, cat):
    chosen = {}
    for i, r in enumerate(rows):
        if len(r["mask"]["active"]) or not r["identity"]["use_established"]:
            continue
        mapped = cat["t"][np.asarray(r["matched_support"]["weak"], "i4")]
        if not (mapped >= 0).any():
            continue
        prev = chosen.setdefault(r["g"], i)
        if rows[prev]["fp"] != r["fp"]:
            raise ValueError("Use one parent fingerprint per historical identity.")
        assert rows[prev]["mask"] == r["mask"]
    return np.array([chosen[g] for g in sorted(chosen)], "i4")


def neighbours(z, m, t):
    # Closest matching observed witness among the 512 retained neighbours.
    # An all-bank maximum can be available even if its origin is outside them.
    size = t.shape
    out = {}
    for sign, key in ((0, "weak"), (1, "active")):
        group = np.full(size, -1, "i4")
        sim = np.zeros(size, "f")
        doc = group.copy()
        year = group.copy()
        for i, c in enumerate(t):
            d = m["donors"][m["wide_id"][i]]
            assert z["g"][i] not in d
            start = np.searchsorted(z["hist_g"], d)
            stop = np.searchsorted(z["hist_g"], d + 1)
            slots = np.concatenate([np.arange(a, b) for a, b in zip(start, stop)])
            ids = slots[z["hist_y"][slots] == sign]
            targets = z["hist_t"][ids]
            for k, v in enumerate(c):
                j = np.flatnonzero(targets == v)
                if not len(j):
                    continue
                edge = ids[j[0]]
                g = z["hist_g"][edge]
                group[i, k] = g
                year[i, k] = z["hist_year"][edge]
                doc[i, k] = z["hist_doc"][edge]
                sim[i, k] = m["wide_sim"][i, np.flatnonzero(d == g).item()]
                assert np.isclose(sim[i, k], m["peak" if sign else "weak"][i, v], atol=1.0e-6)
        for k, v in dict(donor=group, year=year, doc=doc, similarity=sim).items():
            out[k + "_" + key] = v
    return out


def fallback(path, history, bank, raw, cat, rows, matrices):
    ix = rows_for(rows, cat)
    if not len(ix):
        return
    assert not read(path / "request.json").get("panel")
    from engine import anchors
    from features import T
    from bridge24 import chemistry
    from weakstart24.apply import molecular, fuse
    from workspace.fusion import evaluate, priorities
    from cohorts import writezip
    import lightgbm as lgb
    from threadpoolctl import threadpool_limits

    group = np.asarray([rows[i]["g"] for i in ix], "i4")
    n = len(group)
    mark("Weak-only historical parents", n)
    from workspace import deployment

    reps, outside = deployment.positions(history, [rows[i] for i in ix])
    blocked = np.zeros((n, T), bool)
    w = blocked.copy()
    for k, i in enumerate(ix):
        mask = rows[i]["mask"]
        blocked[k, mask["t"]] = True
        if outside[k]:
            assert all(v["y"] == 0 for v in rows[i]["profile"])
            w[k, [v["t"] for v in rows[i]["profile"]]] = True
        else:
            a, b = np.searchsorted(history["hist_g"], [group[k], group[k] + 1])
            assert a < b and np.all(history["hist_y"][a:b] == 0)
            w[k, history["hist_t"][a:b]] = True
        f = cat["t"][np.asarray(mask["weak"], "i4")]
        np.testing.assert_array_equal(np.flatnonzero(w[k]), np.sort(f[f >= 0]))
    assert np.all(w.any(1)) and not (w & ~blocked).any()
    zero = np.zeros_like(w)
    z = dict(history, g=group, i=reps, blocked=blocked, deployment_rows=outside,
             prior_active=zero, prior_weak=w,
             excluded_groups=deployment.hidden_donors([rows[i] for i in ix]))
    e = z["eligible"]
    fps = raw["fp"][ix]
    cert = read(R / "receipt.json")
    trees = {}
    assert (
        cert["cut"] == 2023
        and cert["clock"] == "journal"
        and cert["source"] == "26b5080eace1bffb5b7b7c77c2ae348956ccc41c97d157445960ba0530aa0983"
    )
    for name in ("chem_binary", "chem_lambda"):
        d = cert["heads"][name]
        f = R / name / "model.txt"
        p = R / name / "fit.json"
        assert sha(f) == d["model"] and sha(p) == d["file"] and read(p)["cut"] == cert["cut"]
        trees[name] = (lgb.Booster(model_file=str(f)), read(p)["cfg"])
    with threadpool_limits(1, user_api="blas"):
        m = matrices(z, bank, fps)
        c = chemistry(z, m)
        mol = molecular(z, c, trees)
        heads = evaluate(BASE, z, (fps[:, [0, 1, 3, 4]], zero, zero, zero.astype("f")))
        combo = fuse(mol, {"empty_" + k: v for k, v in heads.items()}, "empty")
        final = combo["combined"]
        ok = ~blocked[:, e]
        assert np.isfinite(final[ok]).all() and np.isneginf(final[~ok]).all()
        from workspace import source_guard
        # No prior active anchors and no panel reports on this fallback.

        unrestricted_score=final
        unrestricted_delta=combo["profile"]
        final,delta,capped=source_guard.weak_correction(z,mol,unrestricted_score,unrestricted_delta)
        extra = ok & source_guard.disputed("established", e)[None, :]
        x = priorities(source_guard.select(z, extra), final, 10)
        t = e[x]
        assert (np.diff(np.sort(t, axis=1), axis=1) > 0).all() and not np.take_along_axis(
            blocked, t, 1
        ).any()
        tar, _ = anchors(z)

        def gather(a):
            return np.take_along_axis(a, x, axis=1)

        dest = path / "weak_scores.npz"
        writezip(
            dest,
            g=group,
            t=t,
            eligible=e,
            blocked=blocked,
            nominees=(ok & ~extra).sum(1),
            source_withheld=extra.sum(1),
            score=final,
            molecular=mol,
            delta=delta,
            response_capped=gather(capped),
            unrestricted_score=unrestricted_score,
            unrestricted_delta=unrestricted_delta,
            priority=gather(final),
            active_support=tar["pop"][t],
            weak_support=tar["weak_n"][t],
            active_similarity=gather(c["all_peak"]),
            weak_similarity=gather(c["all_weak"]),
            **neighbours(z, m, t),
        )
        put(
            path / "weak_scores.json",
            dict(
                policy="empty_combined",
                sha=sha(dest),
                groups=n,
                bank=sha(LOCAL / "bank/receipt.json"),
                models=sha(R / "receipt.json"),
                cpu=sha(BASE / "checks.json"),
                source=sha(Path(__file__)),
                formula=sha(HERE.parent / "weakstart24/apply.py"),
                inference=sha(HERE / "fusion.py"),
            ),
        )
        mark("Weak-only forecasts ready", n)


def checked(path):
    p = path / "weak_scores.json"
    if not p.exists():
        return None
    data = path / "weak_scores.npz"
    cert = read(p)
    assert (
        cert["policy"] == "empty_combined"
        and sha(data) == cert["sha"]
        and cert["source"] == sha(Path(__file__))
    )
    assert cert["bank"] == sha(LOCAL / "bank/receipt.json") and cert["models"] == sha(R / "receipt.json")
    assert cert["cpu"] == sha(BASE / "checks.json") and cert["formula"] == sha(
        HERE.parent / "weakstart24/apply.py"
    )
    assert cert["inference"] == sha(HERE / "fusion.py")
    with np.load(data) as f:
        raw = {k: f[k] for k in f}
    assert len(raw["g"]) == cert["groups"]
    return raw


def present(r, raw, registry, cat, docs):
    if raw is None:
        return None
    q = np.flatnonzero(raw["g"] == r["g"])
    if not len(q):
        return None
    n = q.item()
    t = raw["t"][n]
    e = raw["eligible"]
    assert len(t) == 10 and not np.isin(t, r["mask"]["t"]).any() and not r["mask"]["active"]
    assert np.array_equal(np.flatnonzero(raw["blocked"][n]), r["mask"]["t"])
    order = np.asarray([{int(v): i for i, v in enumerate(e)}[int(a)] for a in t])
    np.testing.assert_array_equal(raw["priority"][n], raw["score"][n, order])
    np.testing.assert_allclose(raw["score"][n, order], raw["molecular"][n, order] + raw["delta"][n, order])
    assert np.all(np.diff(raw["priority"][n]) <= 0)
    result = []
    for j, a in enumerate(t):

        def val(k):
            return raw[k][n, j].item()

        refs = []
        for sign in ["active", "weak"]:
            donor = val("donor_" + sign)
            if donor < 0:
                continue
            assert donor != r["g"]
            doc = docs.iloc[val("doc_" + sign)]
            refs.append(
                dict(
                    group=donor,
                    similarity=val("similarity_" + sign),
                    sign=sign,
                    reference=doc.publication_id or doc.doc,
                    year=val("year_" + sign),
                )
            )
        item = registry[str(cat["legacy_acc"][a])]
        result.append(
            dict(
                item,
                rank=j + 1,
                score=val("priority"),
                weak_history=True,
                **({"response_capped":True} if val("response_capped") else {}),
                response_shift=float(raw["delta"][n, order[j]]),
                active_support=int(val("active_support")),
                weak_support=int(val("weak_support")),
                active_similarity=val("active_similarity"),
                weak_similarity=val("weak_similarity"),
                profile=None,
                protein=[],
                witnesses=refs,
                established=True,
            )
        )
    return dict(
        name="Established",
        budget=2117,
        excluded=len(r["mask"]["established_t"]),
        nominees=int(raw["nominees"][n]),
        source_withheld=int(raw["source_withheld"][n]),
        method="weak_history",
        fit_year=2023,
        evidence_snapshot=2025,
        targets=result,
    )
