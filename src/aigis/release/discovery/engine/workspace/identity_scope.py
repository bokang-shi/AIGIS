"""Attach parent-level attribution to grouped observations without narrowing any exclusion.
Read the same signed development pool as operational.build_history, restricted to the approved group.
"""

import json
from pathlib import Path
import numpy as np
from paths24 import N, A, EVIDENCE, sha, table
from workspace.evidence import annotate, index_reports, reviewed_route
from expanded import parents
from research.phase20.molecules import canonical


def describe(rows, ids, view):
    groups = sorted({r["g"] for r in rows if "g" in r})
    if not groups:
        return
    a, _, h, docs = view
    allowed = table(A / "study_docs.tsv.gz", ["allow"]).allow.to_numpy()
    assert len(allowed) == len(docs)
    path = N / "reviewed24/reports.npz"
    spec = json.loads((path.parent / "operational/provenance.json").read_bytes())
    assert sha(path) == next(v for k, v in spec["sources"].items() if Path(k).name == "reports.npz")
    with np.load(path) as r, np.load(EVIDENCE / "reasons.npz") as rules, np.load(EVIDENCE / "values.npz") as details:
        ix = np.isin(r["g"], groups)
        x = {k: r[k][ix] for k in ["g", "i", "row", "doc", "year", "y", "ep", "source"]}
        x["reason"] = rules["reason"][ix]
        x.update({k: details[k][ix] for k in ("value", "rel", "ref", "assay", "uncertain_origin")})
        if "lower_nm" in details:
            x.update({k: details[k][ix] for k in ("lower_nm", "upper_nm")})
    entries = index_reports(x)
    selected = np.flatnonzero(np.isin(h["h_g"], groups))
    # Withheld observations remain in the exclusion mask and cannot support an anchor.
    # Join only observations with a released, unconflicted sign and require exact count/identity parity.
    by = {}
    for j in selected:
        by[int(h["h_g"][j]), int(h["h_row"][j])] = j
    records = {}
    for k, key in enumerate(zip(x["g"], x["row"])):
        j = by.get(key)
        if j is not None and x["reason"][k] == 0:
            assert x["y"][k] == h["h_y"][j] and allowed[int(x["doc"][k])]
            records.setdefault(j, []).append(k)
    assert all(len(records.get(j, [])) == int(h["h_count"][j]) for j in selected)
    # A canonical isomeric SMILES match is stronger than group membership.
    address = sorted({int(x["i"][k]) for k in np.flatnonzero(np.isin(x["reason"], [0, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]))})
    if address:
        assert not ids["veto"][address].any()
        sm, _ = parents(np.array(address, dtype="i4"))
    else:
        sm = []
    text = {}
    for i, s in zip(address, sm):
        try:
            text[i] = canonical([s])[0]
        except (ValueError, TypeError):
            text[i] = None
    for r in rows:
        if "g" not in r:
            continue
        g = r["g"]
        hist = r["evidence"]
        names = set()
        exact = 0
        partial = 0
        other = 0
        unresolved = 0
        support = {"active": [], "weak": []}
        for rec in hist:
            annotate(rec, x, entries.get((g, int(rec["row"])), ()), r["smiles"], text, docs)
            if rec["status"] not in support:
                continue
            j = by[g, int(rec["row"])]
            ix = records[j]
            assert int(rec["reports"]) == len(ix)
            names.update(text[int(x["i"][k])] for k in ix)
            match = [k for k in ix if text[int(x["i"][k])] == r["smiles"]]
            undetermined = sum(text[int(x["i"][k])] is None for k in ix)
            assert len(match) + undetermined <= len(ix)
            if match:
                support[rec["status"]].append(int(rec["row"]))
                if len(match) == len(ix):
                    scope = "parent"
                    exact += 1
                else:
                    scope = "mixed"
                    partial += 1
            elif undetermined:
                scope = "unverified"
                unresolved += 1
            else:
                scope = "group"
                other += 1
            ref = None
            parent_first = None
            parent_last = None
            parent_ep = []
            if match:
                parent_first = int(min(x["year"][k] for k in match))
                parent_last = int(max(x["year"][k] for k in match))
                parent_ep = [
                    ("Ki", "Kd", "IC50", "EC50")[j] for j in sorted(set(int(x["ep"][k]) for k in match))
                ]
                first = min(match, key=lambda k: (x["year"][k], x["i"][k], x["doc"][k]))
                doc = int(x["doc"][first])
                ref = str(docs.publication_id.iat[doc] or docs.doc.iat[doc])
            rec.update(
                identity_scope=scope,
                parent_records=len(match),
                unresolved_parent=undetermined,
                parent_reference=ref,
                parent_first=parent_first,
                parent_last=parent_last,
                parent_endpoints=parent_ep,
            )
        mapped = a["t"][np.array(support["active"], "i4")]
        weak = a["t"][np.array(support["weak"], "i4")]
        exact_anchor = bool((mapped >= 0).any())
        est_anchor = bool(a["legacy_ok"][mapped[mapped >= 0]].any())
        weak_mapped = bool((weak >= 0).any())
        route = reviewed_route(support["active"], support["weak"], r["mask"]["active"])
        r["identity"] = dict(
            parent_only=exact,
            mixed=partial,
            group_only=other,
            unverified=unresolved,
            signed_parents=len(names - {None}),
            matched_active=len(support["active"]),
            matched_weak=len(support["weak"]),
            scope="Canonical isomeric parent SMILES within a broader historical identity group",
            same_parent_active=exact_anchor,
            same_established_active=est_anchor,
            same_parent_weak=weak_mapped,
            matched_conflicts=sum(v["status"] == "conflict" and v["basis"] != "identity_group" for v in hist),
            matched_withheld=sum(v["status"] == "withheld" and v.get("parent_observations", 0) > 0 for v in hist),
            reviewed_route=route,
            use_reviewed=route is not None,
            use_established=exact_anchor or (not r["mask"]["active"] and weak_mapped),
        )
        r["matched_support"] = support


def allow(r, key):
    return r.get("identity", {}).get(key, False)
