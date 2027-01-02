"""Read only operator-pinned historical aliases and exact query-only parent profiles."""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path

import numpy as np


def asset(name: str) -> Path | None:
    root = os.environ.get("AIGIS_DISCOVERY_DEPLOYMENT")
    if root is None:
        return None
    from aigis.release.discovery import _digest, _index

    pins = _index().get("deployment", {})
    if not root or name not in pins:
        raise ValueError("Unregistered Additional targets deployment file.")
    root = Path(root).resolve(strict=True)
    target = (root / name).resolve(strict=True)
    if not target.is_relative_to(root) or _digest(target) != pins[name]:
        raise ValueError("Additional targets deployment file mismatch.")
    return target


@lru_cache(maxsize=1)
def _library(root):
    if not root:
        return None
    # This cache lives only for one isolated worker. No client-provided path.
    path = asset("recovered.json")
    if not path or root != os.environ.get("AIGIS_DISCOVERY_DEPLOYMENT"):
        raise RuntimeError("Missing deployment-only lookup.")
    data = json.loads(path.read_bytes())
    if data.get("version") != 1:
        raise RuntimeError("Unexpected deployment lookup format.")
    return data


def bridge(group):
    """Additional prior masks for registrations proven to share a parent."""
    lib = _library(os.environ.get("AIGIS_DISCOVERY_DEPLOYMENT"))
    if lib is None:
        return None
    return lib.get("live", {}).get(str(int(group)))


def lookup(value, *, cid):
    lib = _library(os.environ.get("AIGIS_DISCOVERY_DEPLOYMENT"))
    if lib is None:
        return None
    if cid:
        key = lib["ids"].get(value)
    else:
        from research.phase20.molecules import canonical

        key = lib["smiles"].get(canonical([value])[0])
    if key is None:
        return None
    row = lib["parents"][key]
    assert row["deployment"] == key and lib["smiles"][row["smiles"]] == key
    # Do not expose the mutable cache contents even inside the isolated job.
    from copy import deepcopy

    return dict(deepcopy(row), cid=value if cid else None)


def checked(row):
    """Reject altered signs, exclusions or parent-group identities before use."""
    expected = lookup(row["cid"] or row["smiles"], cid=row["cid"] is not None)
    if expected is None or expected != {k:v for k,v in row.items() if k not in ("slot", "label")}:
        raise ValueError("Unexpected deployment-only parent profile.")
    assert row["g"] >= 2_000_000
    return row


def pack(row):
    from rdkit import DataStructs
    from aigis._molecule import fingerprints

    checked(row)
    values = np.vstack([np.frombuffer(DataStructs.BitVectToBinaryText(f), dtype="u1")
                        for f in fingerprints(row["smiles"])])
    assert values.shape == (5, 256) and hashlib.sha256(values).hexdigest() == row["fp"]
    return values


def _extend(z, rows, prefix):
    """A transient view for query features only. Never append to a persisted table."""
    payload = [dict(v, g=r["g"], i=-1, strength=v["px"], endpoint=v["ep_mask"])
               for r in rows for v in r["profile"]]
    assert payload and payload[0]["g"] > z[prefix + "g"][-1]
    assert [x["g"] for x in payload] == sorted(x["g"] for x in payload)
    added = {}
    for name, original in z.items():
        if name.startswith(prefix):
            field = name[len(prefix):]
            added[name] = np.concatenate([original, np.array([r[field] for r in payload],dtype=original.dtype)])
    return added


def attach(z, row):
    """A single Reviewed request. Only its own query profile is added and it is self-excluded."""
    checked(row)
    assert len(z["h_g"]) and row["g"] > z["h_g"][-1]
    # Drop a proven same-parent alias before building this single query's
    # molecular neighbourhood and live co-occurrence features.
    groups = row.get("excluded_groups", [])
    if groups:
        keep = ~np.isin(z["h_g"], groups)
        z.update({k:v[keep] for k,v in z.items() if k.startswith("h_")})
        assert not np.isin(z["h_g"], groups).any()
    z.update(_extend(z, [row], "h_"))
    z["deployment_group"] = row["g"]


def positions(history, rows):
    """Resolve normal donor addresses, with -1 an explicit no-donor marker."""
    group = np.array([row["g"] for row in rows], "i4")
    outside = np.array(["deployment" in row for row in rows], bool)
    ids = history["donors"]
    index = np.searchsorted(ids, group)
    assert np.array_equal(index == len(ids), outside)
    assert np.array_equal(ids[index[~outside]], group[~outside])
    reps = np.full(len(group), -1, "i4")
    reps[~outside] = history["reps"][index[~outside]]
    for i in np.flatnonzero(outside):
        checked(rows[i])
    return reps, outside


def hidden_donors(rows):
    """Map selected query slots to signed donor groups barred for that query."""
    return {i:r["excluded_groups"] for i,r in enumerate(rows) if r.get("excluded_groups")}


def query_inputs(z, rows):
    """Only query summaries may see these profiles. All target support is frozen."""
    virtual = [r for r in rows if "deployment" in r]
    if not virtual:
        return z, None
    from engine import anchors

    view = dict(z, **_extend(z, virtual, "hist_"))
    targets, _ = anchors(z)
    _, query = anchors(view)
    for i, active in enumerate(z["prior_active"]):
        pop = targets["pop"][active]
        assert len(pop)
        query["large"][i] = pop.max()
        query["small"][i] = pop.min()
    return view, (targets, query)
