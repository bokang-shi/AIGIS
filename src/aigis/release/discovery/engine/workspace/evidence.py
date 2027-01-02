"""Preserve measurement provenance independently of eligibility for ranking."""

from collections import Counter, defaultdict
import numpy as np

ENDPOINTS = ("Ki", "Kd", "IC50", "EC50")
RELATIONS = ("", "=", ">", ">=", "<", "<=")
REASONS = (
    "eligible", "ineligible_or_indeterminate", "date_or_source",
    "assignment_review", "nonhuman_assay", "origin_unverified",
    "ambiguous_interval", "withheld_conflict", "invalid_interval",
    "source_assignment", "source_units", "source_species",
    "source_endpoint", "cross_source_conflict",
    "source_retracted", "cellular_readout",
)
SOURCE_REVIEW = frozenset((
    "source_assignment", "source_units", "source_species", "source_endpoint",
    "source_retracted", "cellular_readout",
))
LIMIT_NM = 1000


def direction(value, relation):
    """Only a bound proving one side of the 1 µM split has a direction."""
    if not np.isfinite(value) or value <= 0:
        return None
    if relation in ("<", "<=", "=") and value <= LIMIT_NM:
        return "active"
    if (relation in (">", ">=", "=") and value > LIMIT_NM) or (relation == ">" and value == LIMIT_NM):
        return "weak"
    return None


def reviewed_route(matched_active, matched_weak, group_active):
    if matched_active:
        if not group_active:
            raise ValueError("An active parent must have a corresponding group observation.")
        return "signed_mix"
    if matched_weak and not group_active:
        return "chemical_neighbours"
    return None


def index_reports(x):
    out = defaultdict(list)
    for k, key in enumerate(zip(x["g"], x["row"])):
        out[key].append(k)
    return out


def classify(rows, flags):
    """Return one honest reason for the display, retaining every exclusion in the mask."""
    valid = [r for r in rows if r["reason"] == "eligible"]
    signs = {r["side"] for r in valid}
    if len(signs) == 2:
        if len({item["side"] for item in valid if item["form"] == "parent"}) < 2:
            return "conflict", "identity_group"
        within = defaultdict(set)
        for item in valid:
            if item["form"] == "parent":
                within[item["endpoint"]].add(item["side"])
        return "conflict", ("within_endpoint" if any(len(s) > 1 for s in within.values())
                            else "between_endpoints")
    if signs:
        return next(iter(signs)), "concordant"
    if any(item["reason"] == "withheld_conflict" for item in rows):
        return "withheld", "prior_conflict"
    if any(item["reason"] == "cross_source_conflict" for item in rows):
        return "withheld", "cross_source_conflict"
    if any(item["reason"] in SOURCE_REVIEW for item in rows):
        return "withheld", "source_review"
    if any(item["reason"] in ("ambiguous_interval", "invalid_interval") for item in rows):
        return "withheld", "interval_review"
    if any(item["reason"] in ("nonhuman_assay", "origin_unverified", "assignment_review") for item in rows):
        return "withheld", "assay_review"
    if flags & 32:
        return "mechanism", "curated_exclusion"
    if flags & 512:
        return "unsigned", "source_exclusion"
    if rows:
        return "unsigned", "no_eligible_measurement"
    if flags & 16:
        return "unsigned", "registration"
    if flags & 1:
        return "unsigned", "no_eligible_measurement"
    if flags & 8:
        return "unsigned", "related_assignment"
    return "unsigned", "reference_only"


def annotate(rec, x, indices, parent, structures, docs):
    observations = []
    for k in indices:
        reason = REASONS[int(x["reason"][k])]
        entry = dict(reason=reason)
        if reason in SOURCE_REVIEW or reason in ("eligible", "nonhuman_assay", "origin_unverified", "ambiguous_interval",
                      "withheld_conflict", "invalid_interval", "cross_source_conflict"):
            entry["endpoint"] = ENDPOINTS[int(x["ep"][k])]
            source = docs.iloc[int(x["doc"][k])]
            structure = structures.get(int(x["i"][k]))
            form = ("parent" if structure == parent else "related") if structure else "unverified"
            value = float(x["value"][k])
            rel = RELATIONS[int(x["rel"][k])]
            side = direction(value, rel)
            assert side == ("active" if x["y"][k] == 1 else "weak") and x["y"][k] >= 0
            entry.update(
                form=form, relation=rel, value_nm=value, year=int(x["year"][k]),
                reference=source.publication_id or source.doc,
                source="ChEMBL 34" if x["source"][k] < 3 else "BindingDB",
                source_id=int(x["ref"][k]), assay_id=int(x["assay"][k]) or None,
                origin_uncertain=bool(x["uncertain_origin"][k]),
            )
            if reason in SOURCE_REVIEW:
                # The source was retracted or cannot support this direct potency.
                # Keep the locator. A stored number would imply a verified human potency.
                entry.update(relation=None, value_nm=None)
            elif "lower_nm" in x and np.isfinite(x["lower_nm"][k]):
                low = float(x["lower_nm"][k])
                high = float(x["upper_nm"][k])
                assert 0 < low <= high < np.inf
                if reason == "eligible":
                    assert (side == "active" and high <= LIMIT_NM) or (side == "weak" and low > LIMIT_NM)
                # The source's first endpoint alone must never be exported as an exact potency.
                entry.update(lower_nm=low, upper_nm=high, relation="range", value_nm=None,
                             source_relation=rel, source_value_nm=value)
            elif reason in ("ambiguous_interval", "invalid_interval"):
                raise ValueError("Missing potency interval.")
            if reason == "eligible":
                entry["side"] = side
        observations.append(entry)
    status, basis = classify(observations, int(rec["flags"]))
    # Never expose a hidden sign, let a conflict become an anchor or promote a curated mechanism.
    if status in ("active", "weak"):
        assert rec["status"] == status
    else:
        assert rec["status"] == "unsigned"
    items = [v for v in observations if "form" in v]
    items.sort(key=lambda v: (v["form"] != "parent", v["year"], v["source_id"]))
    signed = [v for v in items if "side" in v]
    if status == "conflict":
        # Show at least one witness on each side before bounded truncation.
        start = [next(v for v in signed if v["side"] == side) for side in ("active", "weak")]
        items = start + [v for v in items if v is not start[0] and v is not start[1]]
    rec["status"] = status
    rec["basis"] = basis
    if observations:
        rec["counts"] = dict(Counter(v["reason"] for v in observations))
    if items:
        rec["observations"] = items[:12]
        rec["omitted_observations"] = max(0, len(items) - 12)
    if status in ("conflict", "withheld"):
        matching = [v for v in items if v["form"] == "parent"]
        rec["identity_scope"] = (("parent" if len(matching) == len(items) else "mixed") if matching
                                 else "group" if items and all(v["form"] == "related" for v in items)
                                 else "unverified")
        rec["detail_endpoints"] = sorted({v["endpoint"] for v in items})
        rec["parent_observations"] = len(matching)
        if items:
            rec["detail_year"] = min(v["year"] for v in items)
    return status
