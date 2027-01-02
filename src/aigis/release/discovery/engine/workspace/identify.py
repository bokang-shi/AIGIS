"""Resolve each authorised query identity and its complete exclusion closure.
Private worker in Reviewed import namespace. Raw SMILES stay off process arguments.
"""
import os, json, sys, re
from types import SimpleNamespace
from pathlib import Path
import known, operational
from workspace.supplement import extend, known_mechanisms
from workspace import deployment
from workspace.identity_scope import describe, allow
import numpy as np
import pandas as pd
from paths24 import JOB, A, mark, read, sha, put
from research.phase20.molecules import canonical
from rdkit import rdBase
from expanded import parents
from threadpoolctl import threadpool_limits


def prep(smiles, value):
    return SimpleNamespace(g=None, cid=value if not smiles else None, mid=None, smiles=smiles)


def evidence(g):
    m = operational.direct(g)
    m, e, extra, added = extend(g, m, operational.evidence(g), operational.view()[0], operational.RELATED)
    return {k: v.tolist() for k, v in m.items()}, e.fillna("").to_dict(orient="records"), extra, added


def run(path):
    payload = json.loads((path / "request.json").read_bytes())
    rows = payload["queries"]
    ids = read(A / "identity.npz", "nc", "g", "mid", "veto", "fp", "cid")
    uses = [
        (i, r["compound"])
        for i, r in enumerate(rows)
        if re.fullmatch("CHEMBL[1-9][0-9]{0,9}", r["compound"])
    ]
    locations = {}
    if uses:
        lookup = pd.Index(ids["cid"])
        ix = lookup.get_indexer([v for _, v in uses])
        mask = (ix >= 0) & ~ids["veto"][ix.clip(min=0)]
        if mask.any():
            sm, _ = parents(ix[mask])
            locations = {uses[j][0]: value for j, value in zip(np.flatnonzero(mask), sm)}
    out = []
    for i, r in enumerate(rows):
        name = r["label"]
        v = r["compound"]
        try:
            cid = bool(re.fullmatch("CHEMBL[1-9][0-9]{0,9}", v))
            restored = deployment.lookup(v, cid=cid)
            if restored is not None:
                assert i not in locations
                out.append(dict(restored, slot=i, label=name))
                continue
            if cid and i not in locations:
                raise ValueError()
            text = canonical([locations[i] if cid else v])[0]
            g, fp = known.identify(prep(text, v), ids)
            if cid and g != known.identify(prep(None, v), ids)[0]:
                raise ValueError()
            m, e, extra, added = evidence(g)
            out.append(
                dict(
                    slot=i,
                    label=name,
                    g=g,
                    smiles=text,
                    cid=v if cid else None,
                    fp=__import__("hashlib").sha256(fp).hexdigest(),
                    mask=m,
                    evidence=e,
                    mechanisms=known_mechanisms(g, text),
                    measured=extra,
                    added=added,
                )
            )
        except (ValueError, TypeError, OverflowError):
            out.append(
                dict(
                    slot=i,
                    label=name,
                    issue="Use a single recognised parent SMILES or an eligible ChEMBL ID with a historical record.",
                )
            )
    with rdBase.BlockLogs():
        describe([r for r in out if "deployment" not in r], ids, operational.view())
    put(path / "identity.json", out)
    mark("Resolved", sum("g" in r for r in out), "of", len(rows))


def reviewed(path):
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    data = json.loads((path / "identity.json").read_bytes())
    scored = {}
    senders = {
        x["label"]
        for x in json.loads((path / "request.json").read_bytes()).get("panel", {}).get("measurements", [])
    }
    weak_only = []
    for row in data:
        if "g" not in row or not allow(row, "use_reviewed") or row["label"] in senders:
            continue
        if row["identity"]["reviewed_route"] == "chemical_neighbours":
            weak_only.append(row)
            continue
        opt = SimpleNamespace(
            g=None,
            cid=None,
            mid=None,
            smiles=row["smiles"],
            use_stored=True,
            active=None,
            weak=[],
            measured=row["measured"],
            year=None,
            clock="paper",
            cut=2025,
            mode="signed_mix",
            top=10,
        )
        key = (row["g"], row["smiles"])
        if key not in scored:
            scored[key] = known.score(opt, recovery=row if "deployment" in row else None)
        loc = scored[key]
        r = json.loads((loc / "receipt.json").read_bytes())
        assert r["group"] == row["g"] and r["query_fp_sha"] == row["fp"]
        put(path / f"reviewed_{row['slot']}.json", dict(src=str(loc), sha=sha(loc / "receipt.json")))
    if weak_only:
        from workspace.unanchored import predict
        originals = [r for r in weak_only if "deployment" not in r]
        if originals:
            predict(path, originals)
        for row in weak_only:
            if "deployment" in row:
                predict(path, [row])


if __name__ == "__main__":
    where = Path(sys.argv[2]).resolve(strict=True)
    assert where == JOB
    with rdBase.BlockLogs(), threadpool_limits(2):
        {"identity": run, "reviewed": reviewed}[sys.argv[1]](where)
