import json
import pandas as pd
import numpy as np
from paths24 import A, EVIDENCE, sha, pin, table
from cohorts import encodepair, SEQSTRIDE
from prepare import load, R
from functools import lru_cache

OUT = R / "operational"
HISTORY = OUT / "history_2025.npz"
CURATED = EVIDENCE / "reviewed.npz"
MASK = OUT / "direct_2025.npz"
MANIFEST = OUT / "provenance.json"
RELATED = {
    537: [536],
    29: [19, 1132, 1133, 1224],
    890: [19, 1132, 1133, 1224],
    1470: [1745],
    2272: [2337],
    895: [893],
}
LAST = 2025
FIT = 2023


def catalogue_data():
    return load(
        R / "catalogue.npz",
        "acc",
        "seq_group",
        "legacy_seq_group",
        "legacy_acc",
        "legacy_ok",
        "t",
        "unique",
    )


@lru_cache(maxsize=1)
def view():
    meta = json.loads(pin(MANIFEST).read_text())
    assert meta["records_through"] == LAST and meta["trained_through"] == FIT
    for f in (HISTORY, MASK):
        assert sha(f) == meta["files"][f.name]
    a = catalogue_data()
    m = load(MASK, "pair", "first", "flags")
    h = load(
        CURATED,
        "h_g",
        "h_row",
        "h_y",
        "h_doc",
        "h_year",
        "h_upper",
        "h_availability",
        "h_count",
        "h_ep_mask",
    )
    docs = table(A / "study_docs.tsv.gz", ["doc", "publication_id"])
    return a, m, h, docs


def direct(g, cut=LAST):
    """Veto arrays for one approved chemical closure. Never infer free access from an empty result."""
    if not isinstance(g, (int, np.integer)) or g < 0 or cut != LAST:
        raise ValueError("Expected a nonnegative group ID and the 2025 operational snapshot")
    a, m, h, docs = view()
    low, high = np.searchsorted(m["pair"], encodepair([int(g), int(g) + 1], 0))
    seq = (m["pair"][low:high] % SEQSTRIDE).astype("i4")
    if not len(seq):
        raise ValueError("No direct evidence on this approved historical identifier")
    row = np.flatnonzero(np.isin(a["seq_group"], seq))
    t = np.flatnonzero(np.isin(a["legacy_seq_group"], seq))
    start, stop = np.searchsorted(h["h_g"], [int(g), int(g) + 1])
    signed = h["h_row"][start:stop]
    y = h["h_y"][start:stop]
    assert np.isin(signed, row).all()
    return dict(
        seq=seq,
        first=m["first"][low:high].copy(),
        flags=m["flags"][low:high].copy(),
        row=row,
        t=t,
        established_t=t[a["legacy_ok"][t]],
        active=signed[y == 1],
        weak=signed[y == 0],
        unsigned=np.setdiff1d(row, signed),
        acc=a["acc"][row],
    )


def evidence(g, cut=LAST):
    """One row per Reviewed accession. Additional legacy-only sequence aliases stay in direct()['t']."""
    u = direct(g, cut)
    a, m, h, docs = view()
    row = u["row"]
    ix = np.searchsorted(u["seq"], a["seq_group"][row])
    flags = u["flags"][ix]
    out = pd.DataFrame(
        dict(
            g=g,
            row=row,
            t=a["t"][row],
            acc=a["acc"][row],
            seq=u["seq"][ix],
            flags=flags,
            first=u["first"][ix],
            gallery=(flags & 4) > 0,
            assignment_risk=(flags & 8) > 0,
            status=np.where(
                np.isin(row, u["active"]), "active", np.where(np.isin(row, u["weak"]), "weak", "unsigned")
            ),
        )
    )
    start, stop = np.searchsorted(h["h_g"], [int(g), int(g) + 1])
    j = slice(start, stop)
    ref = h["h_doc"][j]
    detail = pd.DataFrame(
        dict(
            row=h["h_row"][j],
            study=ref,
            doc=docs.doc.to_numpy()[ref],
            publication_id=docs.publication_id.to_numpy()[ref],
            year=h["h_year"][j],
            last_year=h["h_upper"][j],
            available=h["h_availability"][j],
            reports=h["h_count"][j],
            endpoint_bits=h["h_ep_mask"][j],
        )
    )
    return out.merge(detail, on="row", how="left", validate="1:1")
