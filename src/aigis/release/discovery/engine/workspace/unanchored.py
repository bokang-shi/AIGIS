"""Reviewed candidates for recognised, weak-only parents. No activity seed is imputed."""

import hashlib
from pathlib import Path

import numpy as np
from rdkit import DataStructs

import neighbors
import operational
from aigis._molecule import fingerprints
from paths24 import A, N, read, put, sha
from workspace.chemical import ChemicalEvidence


def predict(path, rows):
    cat, _, _, docs = operational.view()
    established = read(N / "reviewed24/catalogue.npz", "established")["established"]
    size = len(cat["acc"])
    assert len(established) == size == 20429
    h = read(operational.CURATED, "h_i", "h_g", "h_row", "h_year", "h_y", "h_doc", "h_upper", "cut")
    assert h["cut"].item() == 2025 and h["h_upper"].max() <= 2025
    ids = read(A / "identity.npz", "nc", "g", "mid", "veto", "fp")
    if any("deployment" in r for r in rows):
        from workspace import deployment

        assert len(rows) == 1
        deployment.attach(h, rows[0])
    packs, reps = [], []
    for row in rows:
        g = row["g"]
        assert row["identity"]["matched_weak"] and not row["mask"]["active"]
        lo, hi = np.searchsorted(h["h_g"], [g, g + 1])
        assert lo < hi and (h["h_y"][lo:hi] == 0).all()
        assert np.isin(row["matched_support"]["weak"], h["h_row"][lo:hi]).all()
        rep = lo + np.lexsort((h["h_i"][lo:hi], h["h_year"][lo:hi]))[0]
        reps.append(h["h_i"][rep])
        pack = np.vstack([np.frombuffer(DataStructs.BitVectToBinaryText(f), dtype="u1")
                          for f in fingerprints(row["smiles"])])
        assert pack.shape == (5, 256) and hashlib.sha256(pack).hexdigest() == row["fp"]
        packs.append(pack)
    h.update(g=np.array([r["g"] for r in rows], "i4"), i=np.asarray(reps, "i4"))
    chem = neighbors.search(neighbors.kernel(), h, ids, queries=np.stack(packs))
    model = ChemicalEvidence(h, chem["donor_groups"], size)
    for i, row in enumerate(rows):
        blocked = row["mask"]["row"]
        scores, hits = model.score(row["g"], blocked, chem["idx"][i], chem["sim"][i])
        score = scores["chemical"]
        from workspace import source_guard
        if source_guard.disputed("reviewed", np.flatnonzero(score > 0)).any():
            raise ValueError("Unexpected active chemical support for an adjudicated target.")
        targets = []
        for t in model.order(score):
            all_hits = model.witnesses(hits, t, docs)
            pos = next(x for x in all_hits if x["sign"] == "active")
            neg = next((x for x in all_hits if x["sign"] == "weak"), None)
            examples = [pos] + ([neg] if neg else [])
            examples += [x for x in all_hits if x not in examples][:3 - len(examples)]
            targets.append(dict(
                row=int(t), rank=len(targets) + 1, score=float(score[t]),
                active_support=int(model.active[t]), weak_support=int(model.weak[t]),
                active_similarity=pos["similarity"], weak_similarity=neg["similarity"] if neg else None,
                protein=[], witnesses=examples, profile=None, established=bool(established[t]),
                chemical_only=True,
            ))
        output = path / f"chemical_{row['slot']}.json"
        put(output, dict(group=row["g"], query_fp_sha=row["fp"], slot=row["slot"],
                         masked=len(blocked), nominees=int((score > 0).sum()), targets=targets,
                         method="chemical_neighbours", history_cut=2025))
        put(output.with_suffix(".receipt.json"), dict(sha=sha(output), source=sha(Path(__file__)),
                                                     vote=sha(Path(__file__).with_name("chemical.py"))))
