"""Unsigned exclusions and curated annotations for the live research view.
This export is separate from historical model fits and scheduled landmark evaluation.
It cannot change the signs or reconstruct later responses.
"""

from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd
import json
import os
from paths24 import N, EVIDENCE, sha

HERE = Path(__file__).resolve()
OUT = N / "live24" / "registrations36"
CAT = N / "reviewed24" / "catalogue.npz"
BASE = N / "reviewed24" / "operational/direct_2025.npz"
# Locked, response-free registration sources from ChEMBL 36.
ITEMS = {
    "assay_ids.tsv": "02a5aec0b8fde9b0969f3800d6bfeaf9dbcbdbb45857fa61f77612dd8a4e3020",
    "earlier.tsv": "5aced98150f8b1b8d49392c02c84ae34d099051e02bbd2c285073ba5c427369e",
}


@lru_cache(maxsize=1)
def registrations():
    p = OUT / "exclude.tsv"
    note = json.loads((OUT / "receipt.json").read_bytes())
    if (
        note["inputs"] != ITEMS
        or note["source"] != "0388a566820d45934faf592d566913d6c0ea920e675f63451e3af5bf6b287417"
        or note["catalogue"] != sha(CAT)
        or note["base"] != sha(BASE)
        or note["registrations"] != sha(p)
    ):
        raise RuntimeError("Rebuild the verified live registration index before scoring.")
    rows = pd.read_table(p, dtype={"documents": str})
    assert len(rows) == note["pairs"] and rows.g.nunique() == note["groups"]
    return {int(g): v for g, v in rows.groupby("g")}


@lru_cache(maxsize=1)
def mechanisms():
    result = json.loads((EVIDENCE / "mechanisms.json").read_bytes())
    for key, additions in registration_closure()["annotations"].items():
        result.setdefault(key, []).extend(additions)
    return result


@lru_cache(maxsize=1)
def registration_closure():
    """Parent and salt registrations are a separate, pinned deployment asset."""
    if not os.environ.get("AIGIS_DISCOVERY_DEPLOYMENT"):
        return {"blocks": {}, "annotations": {}}
    from workspace.deployment import asset
    path = asset("registration_closure.json")
    if path is None:
        raise RuntimeError("Missing deployment registration index.")
    data = json.loads(path.read_bytes())
    if data.get("version") != 1 or not all(isinstance(data.get(k), dict) for k in ("blocks", "annotations")):
        raise RuntimeError("Unknown deployment registration index.")
    return data


def known_mechanisms(g, smiles):
    # Exact parent only. Never assign an individual protein the activity of its family.
    return [{k: v for k, v in item.items() if k not in ("parent", "row")}
            for item in mechanisms().get(str(g), ()) if item["parent"] == smiles]


def extend(g, mask, earlier, cat, related):
    block = registrations().get(int(g))
    registrations_by_seq = {int(r.seq): r for r in block.itertuples()} if block is not None else {}
    known = set(map(int, mask["seq"]))
    assert not known & set(registrations_by_seq)
    group = registration_closure()["blocks"].get(str(g), ())
    closure = {int(seq): (int(flag), ref) for seq, flag, ref in group}
    assert len(closure) == len(group)
    assert all((flag & ~512) in (65, 72, 96) or flag == 512 for flag, _ in closure.values())
    if os.environ.get("AIGIS_DISCOVERY_DEPLOYMENT"):
        from workspace.deployment import bridge

        link = bridge(g)
        if link:
            for seq in link["extra"]:
                if seq not in known:
                    flag, ref = closure.get(int(seq), (0, link["label"]))
                    closure[int(seq)] = (flag | 1024, ref)
    # Apply exclusions across the chemical closure, even though annotation is parent-specific.
    # All direct single-protein links were checked against species, variant and sequence.
    curated = set()
    for item in mechanisms().get(str(g), ()):
        if item["kind"] == "SINGLE PROTEIN":
            index = item["row"]
            assert item["members"] == [cat["acc"][index]]
            curated.add(int(cat["seq_group"][index]))
    if not curated and not registrations_by_seq and not closure:
        return mask, earlier, [], 0
    # Single-protein labels are independent from all quantitative evidence.
    # A homologue or uncertain form only removes a nomination.
    assert all(seq in curated for seq, (flag, _) in closure.items() if flag & 32)
    additions = (set(registrations_by_seq) | curated | set(closure)) - known
    related_seq = set()
    for t, ids in related.items():
        if int(cat["legacy_seq_group"][t]) in additions:
            related_seq.update(map(int, cat["legacy_seq_group"][ids]))
    related_seq -= known | set(additions)
    allseq = np.array(sorted(known | set(additions) | related_seq), "i4")
    cur = np.searchsorted(allseq, mask["seq"])
    first = np.full(len(allseq), -1, "i2")
    first[cur] = mask["first"]
    flags = np.array([16 if s in registrations_by_seq else (8 if s in related_seq else 0) for s in allseq], "u2")
    flags[cur] = mask["flags"]
    for seq, (flag, _) in closure.items():
        flags[np.searchsorted(allseq, seq)] |= flag
    if curated:
        flags[np.isin(allseq, list(curated))] |= 32
    if curated or closure:
        earlier = earlier.copy()
        earlier["flags"] = flags[np.searchsorted(allseq, earlier.seq.to_numpy(dtype="i4"))]
    row = np.flatnonzero(np.isin(cat["seq_group"], allseq))
    t = np.flatnonzero(np.isin(cat["legacy_seq_group"], allseq))
    novel = np.setdiff1d(row, mask["row"])
    assert len(novel) >= len(additions)
    newseq = cat["seq_group"][novel]
    docs = [
        "ChEMBL 36 · document " + registrations_by_seq[int(k)].documents
        if k in registrations_by_seq else closure.get(int(k), (0, ""))[1] for k in newseq
    ]
    append = pd.DataFrame(
        dict(
            g=int(g),
            row=novel,
            t=cat["t"][novel],
            acc=cat["acc"][novel],
            seq=newseq,
            flags=flags[np.searchsorted(allseq, newseq)],
            first=-1,
            gallery=False,
            assignment_risk=(flags[np.searchsorted(allseq, newseq)] & 8) != 0,
            status="unsigned",
            publication_id=docs,
        )
    )
    # No historical signed fields, pX values, relative strengths or labels are inferred.
    data = (pd.concat([earlier, append], ignore_index=True).sort_values("row").reset_index(drop=True)
            if len(novel) else earlier)
    assert np.array_equal(data.row.to_numpy(), row) and not data.row.duplicated().any()
    out = dict(
        mask,
        seq=allseq,
        first=first,
        flags=flags,
        row=row,
        t=t,
        established_t=t[cat["legacy_ok"][t]],
        acc=cat["acc"][row],
        unsigned=np.union1d(mask["unsigned"], novel),
    )
    assert not np.isin(novel, np.r_[mask["active"], mask["weak"]]).any()
    # known.score already supports unsigned measured accessions. Send just
    # one representative per added sequence and retain stored active signs.
    extra = np.setdiff1d(allseq, mask["seq"])
    acc = []
    for s in extra:
        j = np.flatnonzero(cat["seq_group"] == s)
        if len(j):
            acc.append(str(cat["acc"][j[0]]))
    assert len(acc) == len(set(newseq))
    return out, data, acc, len(registrations_by_seq)
