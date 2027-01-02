"""Assemble verified per-parent results inside a single temporary request directory."""

from paths24 import JOB
from aigis import __version__
from aigis.release.discovery.validation import tracks, validate
from pathlib import Path
import csv, json, os, sys, time, subprocess
import numpy as np
from paths24 import N, G, A, V, sha, put, table

HERE = Path(__file__).resolve().parent
LOCAL = N / "live24"
VERSION = "24.8+source-review"  # Version of the additional-target scoring policy.
from workspace import join, weak


def load(p):
    return json.loads(p.read_bytes())


def sources(row):
    return [
        name
        for num, name in [
            (1, "Direct record or sequence equivalent"),
            (2, "Uncertain date or assignment"),
            (4, "Installed ligand reference"),
            (8, "Related assignment under review"),
            (16, "ChEMBL 36 assay registration"),
            (32, "Curated single-protein mechanism or sequence equivalent"),
            (64, "ChEMBL 34 parent or related form"),
            (128, "Verified deployment-only ChEMBL 34 parent group"),
            (256, "BindingDB registration or sequence equivalent"),
            (512, "Underlying assay under source review"),
            (1024, "Verified related registration, exclusion only"),
        ]
        if row["flags"] & num
    ]


def history(r, registry, cat):
    mask = r["mask"]
    out = []
    for row in r["evidence"]:
        acc = row["acc"]
        assert acc == cat["acc"][int(row["row"])]
        bits = int(row["endpoint_bits"] or 0)
        ep = [v for j, v in enumerate(("Ki", "Kd", "IC50", "EC50")) if bits & (1 << j)]

        def year(v):
            return int(v) if v and int(v) > 0 else None

        out.append(
            dict(
                registry[acc],
                status=row["status"],
                **{k: row[k] for k in ("basis", "counts", "observations", "omitted_observations",
                                        "detail_endpoints", "detail_year", "parent_observations") if k in row},
                source=sources(row),
                identity_scope=row.get("identity_scope", "exclusion"),
                parent_records=int(row.get("parent_records", 0)),
                parent_reference=row.get("parent_reference"),
                parent_first=row.get("parent_first"),
                parent_last=row.get("parent_last"),
                parent_endpoints=row.get("parent_endpoints", []),
                first=year(row["year"]) or year(row["first"]),
                last=year(row["last_year"]),
                reports=int(row["reports"] or 0),
                withheld_reports=sum(row.get("counts", {}).get(k, 0) for k in (
                    "nonhuman_assay", "origin_unverified", "assignment_review",
                    "ambiguous_interval", "invalid_interval", "withheld_conflict",
                    "source_assignment", "source_units", "source_species",
                    "source_endpoint", "cross_source_conflict",
                    "source_retracted", "cellular_readout"
                )),
                reference=row["publication_id"] or row["doc"],
                endpoints=ep,
                established=row["t"] in mask["established_t"],
                year_entered=year(row["available"]),
            )
        )
    # A few historical Established accessions have no current reviewed equivalent.
    for t in mask["established_t"]:
        if cat["legacy_to_row"][t] >= 0:
            continue
        acc = str(cat["legacy_acc"][t])
        out.append(
            dict(
                registry[acc],
                status="unsigned",
                source=["Historical accession outside the full human proteome"],
                first=None,
                last=None,
                reports=0,
                reference="",
                endpoints=[],
                established=True,
                year_entered=None,
                identity_scope="exclusion",
                parent_records=0,
                parent_reference=None,
            )
        )
    return sorted(out, key=lambda d: (["active", "weak", "conflict", "withheld", "mechanism", "unsigned"].index(d["status"]), d["accession"]))


def established(r, raw, registry, cat, docs, context=None):
    q = np.flatnonzero(raw["g"] == r["g"])
    if not len(q):
        return None
    ind = int(q.item())
    eligible = raw["t"][ind]
    assert len(eligible) in (256, 266) and not np.isin(eligible, r["mask"]["t"]).any()
    assert np.array_equal(np.flatnonzero(raw["blocked"][ind]), r["mask"]["t"])
    joint = context is not None
    if joint:
        assert len(eligible) == 266
        order = 256 + np.argsort(-raw["panel_score"][ind, 256:], kind="stable")
        assert np.array_equal(order, 256 + np.arange(10))
        detail = context["receivers"][r["label"]]
    else:
        order = np.argsort(-raw["priority"][ind, :256], kind="stable")
        assert np.array_equal(order, np.arange(256))
    acc = cat["legacy_acc"]
    result = []
    for i in order[:10]:

        def val(k):
            return raw[k][ind, i].item()

        assert np.isclose(
            val("priority"),
            val("pre_annual") + val("annual_response") + val("annual_retrieval"),
            atol=1.0e-5,
            rtol=1.0e-6,
        )
        item = registry[str(acc[eligible[i]])]
        evidence = []
        for channel, desc in [
            ("seq", "Sequence"),
            ("family", "Family"),
            ("structure", "Structure"),
            ("pocket", "Pocket"),
            ("esm", "ESM"),
            ("physical", "Physical"),
            ("mf", "Molecular function"),
            ("pathway", "Pathway"),
        ]:
            a = val("anchor_" + channel)
            if a < 0:
                continue
            evidence.append(dict(channel=desc, anchor=str(acc[a]), value=val("b_max_" + channel)))
        witnesses = []
        for state in ("active", "weak"):
            g = val("donor_" + state)
            if g < 0:
                continue
            doc = docs.iloc[val("doc_" + state)]
            witnesses.append(
                dict(
                    group=g,
                    similarity=val("similarity_" + state),
                    sign=state,
                    reference=doc.publication_id or doc.doc,
                    year=val("year_" + state),
                )
            )
        result.append(
            dict(
                item,
                rank=len(result) + 1,
                score=val("priority"),
                primary=val("admitted"),
                source_adjusted=bool(val("source_adjusted")),
                **({"response_capped":True} if val("response_capped") else {}),
                response_shift=val("neural_delta"),
                attenuation=val("attenuation"),
                before_annual=val("pre_annual"),
                annual_response=val("annual_response"),
                annual_retrieval=val("annual_retrieval"),
                active_support=int(val("c_target_pop")),
                weak_support=int(val("c_target_weak_n")),
                active_similarity=val("c_all_peak"),
                weak_similarity=val("c_all_weak"),
                profile=val("g_signed_density"),
                protein=evidence,
                witnesses=witnesses,
                established=True,
            )
        )
        if joint:
            peers = [
                dict(label=name, dice=detail["dice"][name], sign=t["sign"])
                for name, measurements in context["senders"].items()
                for t in measurements
                if t["accession"] == result[-1]["accession"] and detail["dice"][name] > 0.30
            ]
            result[-1].update(
                score=val("panel_score"),
                independent_score=val("priority"),
                independent_rank=val("baseline_rank") or None,
                panel_shift=val("panel_delta"),
                panel_evidence=peers,
            )
            assert np.isclose(val("panel_score"), val("priority") + val("panel_delta"))
    if joint:
        return dict(
            name="Established · Joint Prediction",
            budget=2117,
            excluded=len(r["mask"]["established_t"]),
            nominees=2117 - len(r["mask"]["established_t"]) - detail["source_withheld"],
            source_withheld=detail["source_withheld"],
            method="measured_panel",
            base="annual_selective",
            fit_year=2023,
            evidence_snapshot=2025,
            endpoint=context["endpoint"],
            changes=detail,
            targets=result,
        )
    return dict(
        name="Established",
        budget=2117,
        excluded=len(r["mask"]["established_t"]),
        nominees=int(raw["nominees"][ind]),
        source_withheld=int(raw["source_withheld"][ind]),
        method="annual_selective",
        fit_year=2023,
        evidence_snapshot=2025,
        targets=result,
    )


def chemical(path, r, registry, cat):
    assert r["identity"]["matched_weak"] and not r["mask"]["active"]
    output = path / f"chemical_{r['slot']}.json"
    receipt = load(output.with_suffix(".receipt.json"))
    assert receipt == dict(sha=sha(output), source=sha(HERE / "unanchored.py"), vote=sha(HERE / "chemical.py"))
    data = load(output)
    assert data["group"] == r["g"] and data["query_fp_sha"] == r["fp"] and data["slot"] == r["slot"]
    assert data["history_cut"] == 2025 and data["method"] == "chemical_neighbours"
    assert data["masked"] == len(r["mask"]["row"]) and len(data["targets"]) == min(10, data["nominees"])
    result = []
    previous = float("inf")
    for target in data["targets"]:
        t = target.pop("row")
        assert 0 <= t < len(cat["acc"]) and t not in r["mask"]["row"]
        assert target["rank"] == len(result) + 1 and 0 < target["score"] <= previous
        previous = target["score"]
        assert target["chemical_only"] and not target["protein"] and target["profile"] is None
        assert any(v["sign"] == "active" for v in target["witnesses"])
        assert all(v["group"] != r["g"] and 0 < v["similarity"] <= 1.000001
                   and 0 < v["year"] <= 2025 for v in target["witnesses"])
        result.append(dict(registry[str(cat["acc"][t])], **target))
    if not result:
        return None
    return dict(name="Reviewed · Chemistry only", budget=20429, excluded=data["masked"],
                nominees=data["nominees"], method=data["method"], evidence_snapshot=2025,
                exploratory=True, targets=result)


def reviewed(path, r, registry, cat):
    if r["identity"]["reviewed_route"] == "chemical_neighbours":
        return chemical(path, r, registry, cat)
    assert r["identity"]["reviewed_route"] == "signed_mix"
    note = path / f"reviewed_{r['slot']}.json"
    if not note.exists():
        return None
    ref = load(note)
    p = Path(ref["src"]).resolve(strict=True)
    assert p.parent == JOB / "reviewed/paper_2025" / str(r["g"]) and ref["sha"] == sha(p / "receipt.json")
    card = load(p / "receipt.json")
    assert card["query_fp_sha"] == r["fp"] and card["group"] == r["g"] and card["operational_only"]
    assert (
        card["query"]["mode"] == "signed_mix"
        and card["query"]["use_stored"]
        and card["history_cut"] == 2025
    )
    assert card["query"]["measured"] == r["measured"]
    assert card["code"] == sha(HERE.parent / "reviewed24/known.py")
    for name, digest in card["files"].items():
        assert name == Path(name).name and sha(p / name) == digest
    with np.load(p / "raw.npz") as x:
        cand = x["t"][0]
        v = x["signed_mix"][0]
        from workspace import source_guard
        choice, withheld = source_guard.reviewed(cand, x["names"], x["features"][0], v, 10)
    assert not np.isin(cand, r["mask"]["row"]).any() and len(cand) == card["candidate_budget"]
    assert card["masked"] == len(r["mask"]["row"]) and len(np.unique(cand)) == len(cand)
    y = table(p / "additional.tsv")
    w = table(p / "donors.tsv")
    assert np.array_equal(y.row.to_numpy(), cand[choice]) and len(y) == 10
    np.testing.assert_allclose(y.raw_score.to_numpy(), v[choice], atol=1e-5)
    result = []
    for _, row in y.iterrows():
        acc = row.accession
        assert str(cat["acc"][int(row.row)]) == acc
        evidence = []
        for col, label in [
            ("b_sequence", "Sequence"),
            ("b_esm", "ESM"),
            ("b_family", "Family"),
            ("b_structural", "Structure"),
            ("b_esm_cavity", "Pocket representation"),
            ("b_function", "Molecular function"),
            ("b_network", "Network"),
            ("b_pathway", "Pathway"),
        ]:
            if row[col] > 0:
                evidence.append(dict(channel=label, anchor=None, value=float(row[col])))
        witnesses = [
            dict(group=int(u.donor), sign=str(u.sign), similarity=float(u.similarity))
            for u in w[w.accession == acc].itertuples()
        ]
        assert all(k["group"] != r["g"] for k in witnesses)
        result.append(
            dict(
                registry[acc],
                rank=int(row["rank"]),
                score=float(row.raw_score),
                active_support=int(row.support),
                weak_support=int(row.weak_support),
                active_similarity=float(row.c_best),
                weak_similarity=float(row.c_maxweak),
                profile=float(row.h_co),
                witnesses=witnesses,
                protein=evidence,
                established=str(row.established).lower() == "true",
            )
        )
    return dict(
        name="Reviewed",
        budget=20429,
        excluded=card["masked"],
        nominees=int((~withheld).sum()),
        source_withheld=int(withheld.sum()),
        method="signed_mix",
        targets=result,
    )


def merge(path):
    settings = load(path / "request.json")
    selected = tracks(settings)
    rows = load(path / "identity.json")
    assert [x["label"] for x in settings["queries"]] == [x["label"] for x in rows]
    packet = dict(
        version=VERSION,
        release=__version__,
        mode="Independent Prediction",
        sample="Known parents",
        history=2025,
        fit=2023,
        research=True,
        scope="Historical records through nominal 2025. Registration may be later. Selected ChEMBL 36 assay registrations also exclude targets.",
        overall="Original Established Agreement molecular scores with only the overlap veto lifted in a private process.",
        attribution="Prior exclusions include measurements, gallery assignments, sequence equivalents, verified direct mechanisms and selected ChEMBL 36 registrations. Family annotations supply no individual signs.",
        threshold_nm=1000,
        evidence_policy="Eligible measurements, bounds or intervals wholly at or below 1 µM qualify as active and those wholly above as weak. Discordant signs are excluded. These labels do not establish clinical activity.",
        interpretation="Additional targets are hypotheses for follow-up. Priorities are specific to each track and have no affinity units.",
        results=[],
    )
    if "coverage" in settings:
        packet["coverage"] = settings["coverage"]
    with np.load(N / "reviewed24/catalogue.npz") as f:
        cat = {k: f[k] for k in ("legacy_acc", "legacy_to_row", "acc")}
    names = G / "full/reviewed.tsv"
    assert sha(names) == load(LOCAL / "bank/receipt.json")["source_registry"]
    targets = table(names, ["row", "acc", "gene", "name"])
    assert np.array_equal(targets.row, np.arange(20429)) and np.array_equal(cat["acc"], targets.acc)
    registry = {v.acc: dict(accession=v.acc, gene=v.gene, name=v.name) for v in targets.itertuples()}
    for val in cat["legacy_acc"]:
        if val not in registry:
            registry[str(val)] = dict(accession=str(val), gene="", name="Historical panel accession")
    docs = table(A / "study_docs.tsv.gz", ["doc", "publication_id"])
    raw = {}
    if (path / "established.json").exists():
        assert "established" in selected
        info = load(path / "established.json")
        p = path / "established.npz"
        assert sha(p) == info["sha"] and info["bank"] == sha(LOCAL / "bank/receipt.json")
        assert info["inference"] == sha(HERE / "fusion.py") and info["policy"] == "annual_selective"
        assert info["previous"] == "promote_dark" and info["source"] == sha(HERE / "panel.py")
        assert info["annual_ready"] == sha(N / "yearly24/operating/ready.json")
        assert info["annual_module"] == sha(HERE.parent / "yearly24/predict.py")
        assert info["annual_policy"] == sha(HERE.parent / "yearly24/policy.py")
        assert info["cpu"] == sha(LOCAL / "export/2023/checks.json") and info["all_scores"] == sha(
            path / "all_scores.npz"
        )
        with np.load(p) as z:
            raw = {k: z[k] for k in z.files}
    fallback = weak.checked(path) if "established" in selected else None
    panel = settings.get("panel")
    if panel:
        info_panel = load(path / "disclosures.json")
        assert info_panel["driver"] == join.DRIVER == sha(HERE.parent / "jointplus24/disclosure.py")
        assert info_panel["senders"] == join.prepare(panel, rows)
        packet.update(
            mode="Joint Prediction",
            panel=panel,
            panel_note="Results supplied for distinct panel members at a 1 micromolar split. Only Established receives the signed update. No exchange between recipients.",
        )
    for r in rows:
        slot = r["slot"]
        one = dict(label=r["label"])
        packet["results"].append(one)
        if "issue" in r:
            one["issue"] = r["issue"]
            continue
        one.update(
            smiles=r["smiles"], cid=r["cid"], identity=r["identity"], supplemental_exclusions=r["added"]
        )
        h = history(r, registry, cat)
        lookup = {t["accession"]: t["status"] for t in h}
        assert len(lookup) == len(h)
        one["history"] = h
        one["mechanisms"] = [dict(m, proteins=[registry[k] for k in m["members"] if k in registry])
                             for m in r["mechanisms"]]
        o = load(path / "overall.json")[str(slot)]
        assert len(o["targets"]) == 10 and len(set(o["targets"])) == 10
        assert [k in lookup for k in o["targets"]] == o["prior"]
        one.update(
            withheld=o["withheld"],
            guards=o["guards"],
            overall=[
                dict(
                    registry[k],
                    rank=j + 1,
                    status=lookup.get(k, "unrecorded"),
                    identity_scope=next((t["identity_scope"] for t in h if t["accession"] == k), "none"),
                )
                for j, k in enumerate(o["targets"])
            ],
        )
        if panel and r["label"] in info_panel["senders"]:
            one.update(
                sender=info_panel["senders"][r["label"]],
                established=None,
                reviewed=None,
                explanation="Measured panel member. Additional predictions are for receiving compounds only.",
            )
            continue
        if panel:
            one["joint"] = established(r, raw, registry, cat, docs, info_panel)
            assert len(one["joint"]["targets"]) == 10 and not set(
                v["accession"] for v in one["joint"]["targets"]
            ) & set(lookup)
        scope = r["identity"]
        one["established"] = (
            established(r, raw, registry, cat, docs) if raw and scope["same_parent_active"] else None
        )
        if "established" in selected and not one["established"] and not panel and scope["use_established"]:
            one["established"] = weak.present(r, fallback, registry, cat, docs)
        one["reviewed"] = (
            reviewed(path, r, registry, cat) if "reviewed" in selected and scope["use_reviewed"] else None
        )
        for catname in selected:
            v = one[catname]
            if v is None:
                assert (not scope["use_" + catname] or
                        (catname == "reviewed" and scope["reviewed_route"] == "chemical_neighbours")), (
                    "Missing eligible prediction bundle"
                )
                continue
            if "coverage" in settings and catname == "reviewed":
                # Keep the original keys and legacy response. Only the display name changes.
                v["name"] = "Full human proteome" + (
                    " · Chemistry only" if v["method"] == "chemical_neighbours" else ""
                )
            n = len(v["targets"])
            assert (1 <= n <= 10 if v["method"] == "chemical_neighbours" else n == 10)
            assert not set(t["accession"] for t in v["targets"]) & set(lookup)
            assert len(set(t["accession"] for t in v["targets"])) == n
        if not one["established"] and not one["reviewed"]:
            one["explanation"] = (
                "No eligible protein had enough support. You can still inspect recorded interactions."
                if "reviewed" in selected and scope["reviewed_route"] == "chemical_neighbours" else
                "No qualifying profile matched this parent for the selected coverage. You can still inspect recorded interactions."
            )
        notes = []
        if "deployment" in r:
            notes.append("Deployment-only history for a verified parent or registered salt. Other forms can exclude targets but never supply ranking signs.")
        elif scope["group_only"] or scope["mixed"] or scope["unverified"]:
            notes.append(
                "The history includes related structures or unresolved forms. They exclude known pairs. Group evidence can also inform a ranking once a matching parent qualifies."
            )
        if scope.get("related_active_veto"):
            notes.append("A related form has a qualifying active measurement, so the weak-only fallback is unavailable.")
        if "established" in selected and not one["established"]:
            notes.append(
                "Established requires a matching active in the historical protein bank or a mapped weak-only profile."
            )
            if scope["matched_weak"] and r["mask"]["active"]:
                notes.append(
                    "Weak-only scoring requires no historical active anywhere in the group, including related forms."
                )
        if "reviewed" in selected and not one["reviewed"]:
            if scope["reviewed_route"] == "chemical_neighbours":
                notes.append("No eligible protein in the full human proteome had positive chemical support.")
            else:
                notes.append("Full human proteome prediction requires a matching active, or a matching weak measurement with no active in the group.")
        if one["reviewed"] and one["reviewed"]["method"] == "chemical_neighbours":
            notes.append("The full human proteome ranking uses chemical neighbours because the parent has no qualifying active.")
        for track in ("established", "reviewed", "joint"):
            result = one.get(track)
            if not result:
                continue
            for target in result["targets"]:

                if target.get("response_capped"):
                    assert track in ("established","joint") and target["response_shift"]==0
                    assert target["active_support"]==0 and target["weak_support"]>0
                    note=(target["accession"] + " · Source review withdrew the earlier active evidence. "
                          "The Established ranking excludes a positive historical response adjustment.")
                    if note not in notes:
                        notes.append(note)
                if target.get("source_adjusted"):
                    assert target["protein"] or (track=="joint" and target["panel_shift"]>0)
                    assert target["response_shift"] == target["annual_response"] == target["annual_retrieval"] == 0
        one["eligibility_notes"] = notes
    encoded = json.dumps(packet, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    (path / "result.json").write_text(encoded + "\n", encoding="utf8")
    return packet


def run(request, path, update):
    if not __debug__ or path != JOB:
        raise RuntimeError("Additional targets require an isolated worker with checks enabled.")
    validate(request)
    selected = tracks(request)
    clock = time.monotonic()
    timing = []

    def launch(label, tool, *args):
        update(label)
        cmd = [sys.executable, "-B", "-P", "-u", str(tool), *map(str, args)]
        env = dict(os.environ)
        if tool.name == "identify.py":
            env["PYTHONPATH"] = str(HERE.parent / "reviewed24") + os.pathsep + env["PYTHONPATH"]
        with (path / "job.log").open("ab") as log:
            subprocess.run(
                cmd,
                cwd=JOB,
                env=env,
                check=True,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=log,
                timeout=3600,
            )
        timing.append(dict(stage=label, seconds=round(time.monotonic() - clock, 3)))

    launch("Resolving historical identities", HERE / "identify.py", "identity", path)
    rows = load(path / "identity.json")
    good = [r for r in rows if "g" in r]
    if request.get("panel"):
        groups = {r["g"] for r in good}
        if any(groups.intersection(r.get("excluded_groups", [])) for r in good):
            raise ValueError("Panel check failed. Confirmed aliases cannot exchange results.")
        join.prepare(request["panel"], rows)
    if good:
        fp = {}
        for r in good:
            key = (r["fp"], r.get("deployment"))
            if r["g"] in fp and key != fp[r["g"]]:
                raise ValueError("Use separate requests for distinct parents in the same identity group.")
            fp[r["g"]] = key
        panel = path / "panel.tsv"
        with panel.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, delimiter="\t", lineterminator="\n")
            w.writerow(["query_id", "smiles"])
            w.writerows([["discovery" + str(r["slot"]), r["smiles"]] for r in good])
        launch(
            "Running the installed Agreement scorer",
            HERE.parent / "existing.py",
            V,
            panel,
            path / "ordinary",
            "--audit",
        )
        stage = ("Ranking eligible Established targets" if "established" in selected
                 else "Checking exclusions and the Established comparison")
        launch(stage, HERE / "panel.py", path)
        if "reviewed" in selected and any(r["identity"]["use_reviewed"] for r in good):
            launch("Ranking full human proteome targets", HERE / "identify.py", "reviewed", path)
    update("Checking target exclusions and evidence")
    result = merge(path)
    files = {str(f.relative_to(path)): sha(f) for f in path.rglob("*") if f.is_file()}
    put(
        path / "sealed.json",
        dict(
            version=VERSION,
            seconds=time.monotonic() - clock,
            stages=timing,
            files=files,
            registrations=sha(LOCAL / "registrations36/receipt.json"),
            source={f.name: sha(f) for f in HERE.glob("*.py")},
            bank=sha(LOCAL / "bank/receipt.json"),
        ),
    )
    return result
