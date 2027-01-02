"""Apply the Reviewed ranker to a resolved parent inside its private job."""

import json, hashlib, gc
import numpy as np
import pandas as pd
from paths24 import A, JOB, SOURCES, read, get, table, save, sha, put, mark
from pathlib import Path
from prepare import R, load, write, SIZE
from feature_bank import generate
from signals import Historical
import learn, neighbors

OUT = JOB / "reviewed"


def identify(opt, ids):
    if opt.smiles:
        from rdkit import Chem, DataStructs, rdBase
        from rdkit.Chem.MolStandardize.rdMolStandardize import Uncharger
        from research.phase20.molecules import canonical
        from aigis._molecule import fingerprints

        text = canonical([opt.smiles])[0]
        with rdBase.BlockLogs():
            m = Chem.MolFromSmiles(text)
            keys = [Chem.MolToInchiKey(m), Chem.MolToInchiKey(Uncharger().uncharge(m))]
            if not all(len(k) == 27 for k in keys):
                raise ValueError("Cannot resolve the input connectivity")
            pack = np.vstack(
                [np.frombuffer(DataStructs.BitVectToBinaryText(f), dtype="u1") for f in fingerprints(text)]
            )
        assert pack.shape == (5, 256)
        digest = hashlib.sha256(pack[0]).digest()
        direct = ids["fp"] == np.frombuffer(digest, dtype="V32")[0]
        raw = get(A / "identity.npz", "raw")
        neutral = get(A / "identity.npz", "neutral")
        conn = np.isin(raw, [key[:14].encode() for key in keys])
        conn[: len(neutral)] |= np.isin(neutral, [key[:14].encode() for key in keys])
        match = np.flatnonzero(conn | direct)
        if not len(match) or ids["veto"][match].any() or len(np.unique(ids["g"][match])) != 1:
            raise ValueError("No unique eligible historical chemical identity")
        if not (conn & direct).any():
            raise ValueError(
                "Alias-only or uncertain structure. Use the documented parent or an approved identifier."
            )
        return int(ids["g"][match[0]]), pack
    if opt.g is not None:
        loc = np.flatnonzero((ids["g"] == opt.g) & ~ids["veto"])
    elif opt.cid:
        loc = np.flatnonzero(get(A / "identity.npz", "cid") == opt.cid)
    else:
        loc = np.flatnonzero(ids["mid"] == opt.mid) + int(ids["nc"])
    if not len(loc) or ids["veto"][loc].any():
        raise ValueError("Unknown or ineligible chemical identity")
    g = np.unique(ids["g"][loc]).item()
    return g, None


def stored_profile(z, opt, acc, seq):
    """Locate the historical parent and keep every directly measured exclusion."""
    rows = pd.Index(acc).get_indexer(opt.measured)
    if (rows < 0).any() or len(np.unique(seq[rows])) < len(rows):
        raise ValueError("Unknown or sequence-ambiguous measured accessions.")
    loc = np.flatnonzero((z["h_g"] == z["g"][0]) & (z["h_y"] == 1))
    if not len(loc):
        raise ValueError("No active anchor available.")
    first = loc[np.lexsort((z["h_i"][loc], z["h_year"][loc]))[0]]
    z["i"] = np.asarray([z["h_i"][first]], "i4")
    return rows


def history(z, acc, src):
    loc = np.flatnonzero(z["h_g"] == z["g"][0])
    doc = z["h_doc"][loc]
    reports = table(A / "study_docs.tsv.gz", ["doc", "publication_id"])
    selected = pd.DataFrame(
        dict(
            row=z["h_row"][loc],
            accession=acc[z["h_row"][loc]],
            sign=np.where(z["h_y"][loc] == 1, "active", "weak"),
            first_year=z["h_year"][loc],
            latest_year=z["h_upper"][loc],
            first_doc=reports.doc.to_numpy()[doc],
            publication_id=reports.publication_id.to_numpy()[doc],
            endpoint_bits=z["h_ep_mask"][loc],
            reports=z["h_count"][loc],
        )
    )
    masked = z["blocked_row"]
    blocked = pd.DataFrame(
        dict(row=masked, accession=acc[masked], used_as_evidence=np.isin(masked, selected.row))
    )
    save(src / "signed.tsv", selected)
    save(src / "excluded.tsv", blocked)


def score(opt, *, recovery=None):
    a = load(R / "catalogue.npz", "acc", "seq_group", "unique", "established", "t")
    ids = read(A / "identity.npz", "nc", "g", "mid", "veto", "fp")
    if recovery is None:
        g, provided = identify(opt, ids)
    else:
        from workspace import deployment
        assert recovery["smiles"] == opt.smiles and not opt.measured
        g, provided = recovery["g"], deployment.pack(recovery)
    assert (
        opt.cut == 2025
        and opt.clock == "paper"
        and opt.mode == "signed_mix"
        and opt.use_stored
        and not opt.active
        and not opt.weak
    )
    model_cut = 2023
    import operational
    import operational_kernels

    prior = operational.CURATED
    if recovery is None:
        direct = operational.direct(g)
        provenance = operational.evidence(g)
    else:
        direct = {k:np.array(v) for k,v in recovery["mask"].items()}
        provenance = pd.DataFrame(recovery["evidence"])
    z = load(
        prior,
        "h_g",
        "h_i",
        "h_year",
        "h_doc",
        "h_source",
        "h_row",
        "h_ep",
        "h_upper",
        "h_availability",
        "h_restored",
        "h_px",
        "h_ep_mask",
        "h_count",
        "h_y",
        "cut",
        "clock",
    )
    assert z["cut"] == opt.cut and str(z["clock"]) == opt.clock
    z["g"] = np.asarray([g], "i4")
    if recovery is not None:
        deployment.attach(z, recovery)
    rows = stored_profile(z, opt, a["acc"], a["seq_group"])
    masked = direct["row"]
    supplied_mask = np.isin(a["seq_group"], a["seq_group"][rows])
    z["blocked_row"] = np.union1d(masked, np.flatnonzero(supplied_mask)).astype("i4")
    z["blocked_q"] = np.zeros_like(z["blocked_row"])
    gc.collect()
    address = dict(vars(opt))
    address.update(operational_kernels=sha(operational.OUT / "kernel_receipt.json"))
    src = (
        OUT
        / f"{opt.clock}_{opt.cut}"
        / str(g)
        / hashlib.sha256(json.dumps(address, sort_keys=True).encode()).hexdigest()[:16]
    )
    src.mkdir(parents=True, exist_ok=True)
    history(z, a["acc"], src)
    save(src / "source_evidence.tsv", provenance)
    put(src / "operational_mask.json", {k: v.tolist() for k, v in direct.items()})
    chem = neighbors.search(neighbors.kernel(), z, ids, provided=provided)
    del ids
    gc.collect()
    h = Historical(z, chem, a)
    kernel = operational_kernels.live()
    q, t, names, x = next(generate(h, kernel))
    score = learn.predict(opt.clock, model_cut, x, names, threads=2)
    from cold_context import annotation
    import conditional_features as cf
    import conditional_rank as cr

    prior_data = cf.Prior(z, chem, annotation())
    extra, values = cf.block(prior_data, t, kernel)
    conditional_score = cr.apply(model_cut, score["ensemble"], x, values, np.asarray(names + extra))
    # The original and conditional libraries both have method names. Keep unambiguous outputs.
    additional = dict(conditional_features=values, conditional_names=np.asarray(extra))
    for name, val in conditional_score.items():
        score[name if name not in score else "conditional_" + name] = val
    import signed_rank

    supplement = signed_rank.score("on", model_cut, x, values, np.asarray(names + extra), conditional_score)
    for name, val in supplement.items():
        tag = (
            "signed_mix" if name == "combined" else "selective" if name == "selective" else "signed_" + name
        )
        score[tag] = val
    chosen = score[opt.mode][0]
    from workspace import source_guard
    ix, withheld = source_guard.reviewed(t[0], names, x[0], chosen, opt.top)
    order = t[0, ix]
    assert not np.isin(t, z["blocked_row"]).any() and len(np.unique(t)) == t.size
    explanation = [
        "c_best",
        "c_active_focused",
        "c_maxweak",
        "h_co",
        "h_co_weak",
        "h_overlap",
        "b_structural",
        "b_sequence",
        "b_esm",
        "b_family",
        "b_esm_cavity",
        "b_function",
        "b_network",
        "b_pathway",
        "b_fusion",
    ]
    result = pd.DataFrame(
        dict(
            rank=np.arange(1, len(ix) + 1),
            row=order,
            accession=a["acc"][order],
            support=h.supp[order].astype(int),
            weak_support=h.wn[order].astype(int),
            established=a["established"][order],
            raw_score=chosen[ix],
            **{k: x[0, ix, names.index(k)] for k in explanation},
        )
    )
    donors = chem["idx"][0, 1]
    samples = []
    for target in order:
        signs = h.positive[donors, target].toarray().ravel() - h.weak[donors, target].toarray().ravel()
        for i in np.flatnonzero(signs)[:3]:
            nr = donors[i]
            samples.append(
                dict(
                    accession=a["acc"][target],
                    donor=int(chem["donor_groups"][nr]),
                    similarity=float(chem["sim"][0, 1, i]),
                    sign="active" if signs[i] > 0 else "weak",
                )
            )
    save(src / "donors.tsv", pd.DataFrame(samples, columns=["accession", "donor", "similarity", "sign"]))
    write(
        src / "raw.npz", g=z["g"], i=z["i"], t=t, names=np.array(names), features=x, **additional, **score
    )
    save(src / "additional.tsv", result)
    put(
        src / "receipt.json",
        dict(
            query=vars(opt),
            group=g,
            identity=int(z["i"][0]),
            assets=SOURCES,
            code=sha(Path(__file__)),
            training=sha(R / "rolling" / opt.clock / f"models_{model_cut}/receipt.json"),
            conditional_training=sha(cr.MODEL_DIR / str(model_cut) / "receipt.json"),
            signed_training=sha(signed_rank.folder("on", model_cut) / "manifest.json"),
            history_cut=opt.cut,
            model_cut=model_cut,
            operational_only=True,
            operational_provenance=str(operational.MANIFEST),
            operational_kernels=address.get("operational_kernels"),
            operational_mask=sha(src / "operational_mask.json"),
            query_fp_sha=hashlib.sha256(provided).hexdigest() if provided is not None else None,
            kernel=neighbors.KERNEL,
            masked=len(z["blocked_row"]),
            candidate_budget=t.size,
            universe=SIZE,
            files={p.name: sha(p) for p in src.iterdir() if p.suffix in (".tsv", ".npz")},
            limitations="Research hypotheses, raw priorities. Approved historical parents only. Current static annotations. Uses stored historical evidence. All original vetoes remain in force.",
        ),
    )
    mark("Ready", src)
    return src
