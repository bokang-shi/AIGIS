"""Optional, bounded one-hop updates from a completed part of the user's panel.

New signs cannot enter the history bank. Each disclosed parent is a donor only.
A request fixes one comparable series, one binding endpoint and a 1 uM split.
"""

from pathlib import Path
import numpy as np
from paths24 import N, EVIDENCE, sha, put
from jointplus24 import disclosure
from jointplus24.disclosure import apply_disclosures, rank_targets

DRIVER = sha(Path(disclosure.__file__))
from aigis.release.discovery.validation import validate_panel as validate


def prepare(panel, rows):
    if not panel:
        return {}
    validate(panel, set(r["label"] for r in rows))

    def require(ok, msg):
        if not ok:
            raise ValueError("Panel check failed. " + msg[0].upper() + msg[1:])

    require(all("g" in r for r in rows), "all compounds must resolve to a known parent.")
    require(
        len({r["g"] for r in rows}) == len(rows) and len({r["fp"] for r in rows}) == len(rows),
        "use distinct parents. Repeated fingerprints and aliases cannot exchange results.",
    )
    with np.load(N / "reviewed24/catalogue.npz") as c, np.load(EVIDENCE / "established.npz") as z:
        axis = z["eligible"]
        seq = c["legacy_seq_group"][axis]
        ids = dict(zip(c["legacy_acc"][axis], seq))
        active = {
            r["label"]: bool(
                np.isin(c["t"][np.array(r.get("matched_support", {}).get("active", []), "i4")], axis).any()
            )
            for r in rows
        }
    unique, counts = np.unique(seq, return_counts=True)
    ambiguous = set(unique[counts > 1].tolist())
    who = {r["label"]: r for r in rows}
    data = {}
    for record in panel["measurements"]:
        acc = record["accession"]
        key = record["label"]
        require(
            acc in ids and ids[acc] not in ambiguous and ids[acc] >= 0,
            "choose unambiguous Established accessions.",
        )
        require(
            int(ids[acc]) not in who[key]["mask"]["seq"],
            "a disclosed result already has a direct or related record. Use only new findings.",
        )
        data.setdefault(key, []).append(dict(accession=acc, sign=record["sign"]))
    require(
        all(active.values()),
        "every row needs a historical Established active for the same parent structure.",
    )
    return data


def update(path, panel, rows, fp, final, mask, accession, support, withheld):
    """Return 10 joint slots, per-cell changes and the original full ranks."""
    assert sha(Path(disclosure.__file__)) == DRIVER
    data = prepare(panel, rows)
    indices = {r["label"]: k for k, r in enumerate(rows)}
    donors = np.array([k for k, r in enumerate(rows) if r["label"] in data])
    receivers = np.array([k for k, r in enumerate(rows) if r["label"] not in data])
    assert donors.size and receivers.size and len(fp) == len(rows)
    # The same kernel as the historical chemical grouping, on submitted structures.
    q = fp[receivers]
    d = fp[donors]
    num = np.unpackbits(q[:, None] & d[None], axis=-1).sum(-1)
    den = np.unpackbits(q, axis=-1).sum(-1)[:, None] + np.unpackbits(d, axis=-1).sum(-1)[None]
    dice = (2.0 * num / np.maximum(1, den)).mean(-1)
    gid = np.array([r["g"] for r in rows])
    triples = [(int(gid[indices[k]]), a["accession"], a["sign"]) for k, v in data.items() for a in v]
    revised = final.astype(float, copy=True)
    revised[receivers] = apply_disclosures(
        final[receivers],
        accession,
        gid[receivers],
        gid[donors],
        triples,
        dice,
        blocked=mask[receivers],
        strategy="balanced",
    )
    assert np.array_equal(np.isfinite(revised), ~mask)
    assert np.array_equal(revised[donors], final[donors])
    changes = np.subtract(revised, final, out=np.zeros_like(revised), where=~mask)
    from workspace import source_guard
    joint_hold = source_guard.guided(withheld, changes)
    base = np.where(withheld, -np.inf, final)
    revised = np.where(joint_hold, -np.inf, revised)
    original = rank_targets(base, k=final.shape[1], support=support)
    ranks = np.zeros(original.shape, "i4")
    i, j = np.where(original >= 0)
    ranks[i, original[i, j]] = j + 1
    chosen = rank_targets(revised, k=10, support=support)
    assert (chosen >= 0).all() and not np.take_along_axis(mask, chosen, 1).any()
    assert np.array_equal(ranks > 0, ~(mask | withheld))
    assert not np.take_along_axis(joint_hold, chosen, 1).any()
    details = {}
    for i, j in enumerate(receivers):
        links = {rows[d]["label"]: float(dice[i, k]) for k, d in enumerate(donors)}
        details[rows[j]["label"]] = dict(
            dice=links, changed=int(((changes[j] != 0) & ~joint_hold[j]).sum()),
            source_withheld=int(joint_hold[j].sum()),
            replaced=int(((ranks[j, chosen[j]] > 10) | (ranks[j, chosen[j]] == 0)).sum())
        )
    put(
        path / "disclosures.json",
        dict(driver=DRIVER, endpoint=panel["endpoint"], senders=data, receivers=details),
    )
    return chosen, dict(panel_delta=changes, baseline_rank=ranks, panel_score=revised)
