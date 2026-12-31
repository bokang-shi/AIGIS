"""Validate the complete web request before allocating a worker or reading history."""

import re

LIMIT = 16


def validate(payload):
    if (
        type(payload) is not dict
        or set(payload) not in ({"queries", "reviewed"}, {"queries", "reviewed", "panel"})
        or type(payload["reviewed"]) is not bool
    ):
        raise ValueError("Choose a recognised-compound request and a target catalogue.")
    rows = payload["queries"]
    if type(rows) is not list or not 1 <= len(rows) <= LIMIT:
        raise ValueError("Use 1 to 16 rows for additional targets.")
    labels = set()
    for x in rows:
        if (
            type(x) is not dict
            or set(x) != {"label", "compound"}
            or not all(type(v) is str for v in x.values())
        ):
            raise ValueError("Each row requires a label and one compound.")
        name = x["label"]
        value = x["compound"]
        if not re.fullmatch("[A-Za-z0-9][A-Za-z0-9 ._+-]{0,62}", name) or name in labels:
            raise ValueError("Use short, unique labels starting with a letter or a number.")
        labels.add(name)
        if (
            not 1 <= len(value) <= 2048
            or not value.isascii()
            or any(not 33 <= ord(x) <= 126 for x in value)
        ):
            raise ValueError("Each compound must be a single ChEMBL ID or parent SMILES.")
    if "panel" in payload:
        validate_panel(payload["panel"], labels)
    return payload


def validate_panel(panel, labels):
    if (
        type(panel) is not dict
        or set(panel) != {"endpoint", "comparable", "measurements"}
        or panel.get("comparable") is not True
    ):
        raise ValueError("Use one comparable assay panel and confirm the active threshold.")
    if panel.get("endpoint") not in ("Ki", "Kd", "IC50"):
        raise ValueError("Choose Ki, Kd or IC50 for the shared panel.")
    items = panel["measurements"]
    if type(items) is not list or not 1 <= len(items) <= 512:
        raise ValueError("Use between 1 and 512 measured results in a panel.")
    seen = set()
    for p in items:
        if (
            type(p) is not dict
            or set(p) != {"label", "accession", "sign"}
            or not all(type(x) is str for x in p.values())
        ):
            raise ValueError(
                "Each measurement needs a compound label, UniProt accession and active or weak."
            )
        label, acc, sign = p["label"], p["accession"], p["sign"]
        if label not in labels or not re.fullmatch("[A-Z0-9]{6,10}", acc) or sign not in ("active", "weak"):
            raise ValueError("Use a listed compound, its UniProt accession and a result of active or weak.")
        if (label, acc) in seen:
            raise ValueError("Use one unambiguous result per compound and protein.")
        seen.add((label, acc))
    if len({k for k, t in seen}) == len(labels):
        raise ValueError("Use at least one distinct receiving compound with no disclosed results.")
