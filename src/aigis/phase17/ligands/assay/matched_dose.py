"""Determine a single test concentration without comparing assay responses."""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation

SCALE = {"pM": "0.001", "nM": "1", "uM": "1000", "mM": "1000000", "M": "1000000000"}
TERMS = {
    "conc",
    "concentration",
    "compound concentration",
    "compound conc",
    "test concentration",
    "drug concentration",
    "test compound concentration",
    "test compound conc",
    "test conc",
    "test substance concentration",
    "inhibitor concentration",
    "inhibitor conc",
    "test drug concentration",
}
RE_UNIT = r"(?:[nupm]M|M|[npum]mol/[lL])"
NUMBER = r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+\-]?\d+)?"
VALUE = re.compile(r"(?<![0-9A-Za-z.,])(" + NUMBER + r")\s*(" + RE_UNIT + r")(?![A-Za-z0-9])")


def normalize(s):
    if isinstance(s, bytes):
        s = s.decode("utf-8", "replace")
    return s.replace("μ", "u").replace("µ", "u")


def unit(s):
    clean = normalize(s).strip().replace("mol/L", "M").replace("mol/l", "M")
    return SCALE.get(clean)


def in_nm(number, units):
    multiplier = unit(units)
    if not multiplier:
        return None
    try:
        value = Decimal(normalize(number).strip()) * Decimal(multiplier)
    except (InvalidOperation, ValueError):
        return None
    return value if value.is_finite() and value > 0 else None


def metadata(rows):
    found = set()
    for label, relation, value, units in rows:
        key = re.sub("[^a-z0-9]+", " ", normalize(label).strip().lower()).strip()
        if key not in TERMS:
            continue
        if normalize(relation).strip() not in ("=", "", "\\N"):
            return ()
        v = in_nm(value, units)
        if v is not None:
            found.add(v)
    return tuple(sorted(found))


def description(source):
    """Require one identifiable dose preceded by a test-concentration cue."""
    s = normalize(source)
    matches = list(VALUE.finditer(s))
    if len(matches) != 1:
        return None
    m = matches[0]
    before = s[: m.start()].lower().strip()
    after = s[m.end() :].lower().strip()
    if re.search(r"(?:[0-9.]|[<>~%])\s*(?:to|and|,|or|-|/|–|~|±)?\s*$", before):
        return None
    if not re.search(
        r"\b(?:at|at a concentration of|at concentration of|(?:test |compound |inhibitor )?(?:concentration|conc\.?)\s*(?:of|=|:)|tested at|tested at a concentration of)\s*$",
        before,
    ):
        return None
    if re.search(
        r"\b(?:substrate|ligand|atp|gtp|agonist|cofactor|radioligand|peptide|protein|tracer)\s*(?:concentration\s*)?(?:at|of|=|:)\s*$",
        before,
    ):
        return None
    if re.match(
        r"(?:of |with )?(?:atp|gtp|substrate|agonist|peptide|protein|radioligand|in the presence of|ligand|calcium|magnesium|cofactor|tracer)\b",
        after,
    ):
        return None
    if re.search(r"\b(?:with|using|at)\s*(?:[0-9.]+)\s*(?:mg|ug|ng)/", s.lower()):
        return None
    return in_nm(*m.groups())


def consensus(assay_values, activity_values, description_value):
    """Return exact nM and source code, or zero if absent or contradictory."""
    values = set(assay_values) | set(activity_values)
    metadata_actually_present = bool(values)
    if description_value is not None:
        values.add(description_value)
    if len(values) != 1:
        return 0.0, 0
    return float(next(iter(values))), 2 if metadata_actually_present else 1
