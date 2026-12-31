"""Construct the feature matrix for eligible pairs only."""

import numpy as np
import gc
from engine import anchors, priority, merge, rr, GRAPH, SIGN, biological
from ranking import coactive

CHEM = [
    "wide_peak",
    "wide_mass",
    "wide_sharp",
    "wide_nearest",
    "wide_morgan",
    "wide_local",
    "wide_weak",
    "wide_weak_mass",
    "affinity",
    "inhibition",
    "last3",
    "recent",
    "patent",
    "potency",
    "vote8",
    "vote25",
    "weak8",
    "weak25",
    "active_rate8",
    "active_rate25",
    "all_peak",
    "all_r2peak",
    "all_weak",
    "all_r2weak",
]
ABBR = [
    "all_peak",
    "all_r2peak",
    "all_weak",
    "potency",
    "vote8",
    "vote25",
    "wide_local",
    "link_conditional",
    "co_peak",
    "measured_nbi",
    "nbi",
    "co_prob",
    "graph_measured",
    "signed_flow",
    "graph_followup",
    "followup_active",
    "max_seq",
    "max_esm",
    "max_structure",
    "max_family",
    "max_pocket",
    "max_physical",
    "max_mf",
    "li_seq",
    "sequence_measured",
    "sequence_followup",
    "max_domain_esm",
    "max_pfam",
]


def assemble(z, chem, graph, signed, *, targets=None, orders_override=None, use_shuffle=False):
    g = z["g"]
    a = z["eligible"]
    mask = z["blocked"][:, a]
    tar, qry = anchors(z) if targets is None else targets
    tar["pop"][a]
    orders, score = priority(z, chem, graph, signed)
    if orders_override is not None:
        orders = orders_override
    row, col, ptr, lookup = merge(orders, len(a))
    assert not mask[row, col].any()
    idx = (row, col)
    gathered = {}

    def push(k, x):
        if k in gathered:
            raise ValueError(k)
        if x.shape == mask.shape:
            x = x[idx]
        assert x.shape == row.shape and np.isfinite(x).all(), k
        gathered[k] = x.astype("f", copy=False)

    def extract(group, k, x):
        push(group + "_" + k, x)
        if k in ABBR or k.startswith("base"):
            # Strength relative to alternative available proteins and information from peers.
            m = np.where(mask, 0, x).max(1)
            push(group + "_rel_" + k, x[idx] / np.maximum(m[row], 1e-9))
            push(group + "_max_" + k, m[row])
            if k not in [
                "max_pfam",
                "max_esm",
                "max_mf",
                "max_structure",
                "max_family",
                "max_physical",
                "max_domain_esm",
                "max_pocket",
            ]:
                push(group + "_r_" + k, rr(x, mask)[idx])

    for k, v in tar.items():
        push("c_target_" + k, v[a[col]])
    for k, v in qry.items():
        push("p_query_" + k, v[row])
    for k, v in chem.items():
        if k in ["nearest", "r2"]:
            push("c_query_" + k, v[row])
        else:
            extract("c" if k in CHEM else "p", k, v)
    for k, v in graph.items():
        if k in GRAPH:
            extract("g", k, v)
        elif k not in ["li_reassigned"]:
            extract("m", k, v)
    for k, v in signed.items():
        if k in SIGN:
            extract("g", k, v)
        elif k not in ["reassigned_followup"]:
            extract("m", k, v)
    for k, v in score.items():
        group = {"chem": "c", "graph": "g", "protein": "m", "anchor_protein": "b", "anchor_null": "s"}[k]
        field = {"anchor_protein": "anchor", "anchor_null": "anchor"}.get(k, k)
        extract(group, "base_" + field, v)
    # Receiver contrasts, built entirely from prior signed measurements.
    for k, v in {
        "wide": chem["all_peak"] - chem["all_weak"],
        "r2": chem["all_r2peak"] - chem["all_r2weak"],
        "local": chem["wide_peak"] - chem["wide_weak"],
        "ratio": chem["all_peak"] - chem["nearest"][:, None],
    }.items():
        push("c_delta_" + k, v)
    push("p_delta_agreement", chem["co_clean"] - chem["co_counter"])
    for k in ["8", "25"]:
        y = chem["co" + k]
        w = chem["co_weak" + k]
        push("p_active_rate" + k, (y + 0.001) / (y + w + 0.002))
    push("g_x_chem", score["graph"] * score["chem"])
    push("g_x_co", graph["nbi"] * chem["all_peak"])
    del signed, graph, score, chem
    gc.collect()
    for k, v in coactive(z):
        extract("g", k, v)
    for group in ("b", "s") if use_shuffle else ("b",):
        for k, v in biological(z, group == "s"):
            extract(group, k, v)
        for k in ["seq", "esm", "structure", "family", "pocket", "physical", "mf", "domain_esm"]:
            v = gathered[group + "_max_" + k]
            weak = gathered[group + "_weak_" + k]
            push(group + "_delta_" + k, v - weak)
            if k in ["seq", "esm", "structure", "family"]:
                push(group + "_chem_" + k, v * gathered["c_all_peak"])
                push(group + "_signed_" + k, v * gathered["g_signed_density"])
    return dict(g=g, eligible=a, row=row, col=col, ptr=ptr, **lookup), gathered
