"""Optional historical evidence for independent, screened human target lists.

The caller owns upstream chemistry eligibility and the loaded temporal service.
Provide the same standardized molecules, aligned five packed fingerprints,
graph vectors and language vectors used by the screened predictor. All lists
are zero-based row IDs on the 20,429-row axis. No encoder or archive is imported.

    newer = predict(panel, lines, five, graph, text, refine, orders)
    cached = apply(panel, refine, orders, forecast)

refine is [n, 10], the supported-only order that supplied each mixed list.
orders is {name: [n, 10]}. Every supported subsequence must be a prefix of
refine. Both functions return a fresh dictionary of arrays in the same order.
eligible is an optional [n] boolean mask for additional upstream exclusions.
The three rules are whole_head, head and protected. whole_head operates only
on wholly supported top tens. head and whole_head preserve the first eligible
identity. protected uses the unmodified historical service decision.
"""
import numpy as np

AXIS = "aa8a70f71fe1c5a18bdcff89775e0eff44031f172fc5b9d4b977781e1281a8ec"
SERVICE = "9e3886434e4dc79234526641137e4689e6e1fa111cf34502af96415fd329998c"
ROWS = 20429
RULES = ("whole_head", "head", "protected")


def _require(condition, message):
    if not condition:
        raise ValueError("Temporal placement " + message)


def _order(value, n, extent=ROWS):
    x = np.asarray(value)
    _require(x.shape == (n, 10) and x.dtype.kind in "iu", "needs n by ten integer ranks")
    _require(x.min() >= 0 and x.max() < extent, "target address out of range")
    _require((np.diff(np.sort(x.astype(np.int32), axis=1), axis=1) > 0).all(), "duplicate target")
    return x


def _inputs(panel, refine, orders, rule, eligible):
    meta = panel.meta
    _require(meta.get("axis") == AXIS and meta.get("signature") == SERVICE, "service mismatch")
    known = np.asarray(panel.known)
    allowed = np.asarray(panel.compatible)
    projection = np.asarray(panel.axes)
    _require(known.shape == allowed.shape == (ROWS,) and known.dtype == allowed.dtype == bool,
             "invalid support masks")
    _require(known.sum() == 1593 and allowed.sum() == 1353 and not (allowed & ~known).any(),
             "incompatible support roles")
    _require(projection.shape == (2637,) and projection.dtype.kind == "i"
             and projection.min() >= -1 and projection.max() < ROWS, "incompatible projection")
    _require(rule in RULES and hasattr(orders, "items") and len(orders) > 0, "unknown rule or empty orders")
    n = len(refine)
    _require(1 <= n <= 256, "requires one to 256 rows")
    body = _order(refine, n)
    _require(known[body].all(), "body must be supported")
    gate = np.ones(n, bool) if eligible is None else np.asarray(eligible)
    _require(gate.shape == (n,) and gate.dtype == bool, "eligibility must be a boolean vector")
    out, active = {}, {}
    for key, value in orders.items():
        full = _order(value, n)
        mask = known[full]
        occupants = np.take_along_axis(body, (mask.cumsum(1) - 1).clip(min=0), axis=1)
        _require(np.array_equal(occupants[mask], full[mask]), "supported prefix differs from supplied body")
        use = gate & allowed[full].any(1)
        if rule == "whole_head":
            use &= mask.all(1)
        active[key] = use
        out[key] = full.copy()
    return body, out, active


def _packet(panel, forecast, n):
    legacy = _order(forecast["legacy"], n, len(panel.axes))
    mapped = panel.axes[legacy]
    keep = (mapped >= 0) & panel.compatible[mapped.clip(min=0)]
    _require(np.array_equal(np.where(keep, mapped, -1), forecast["supplement"]), "projection mismatch")
    safe = np.asarray(forecast["safe"])
    matches = np.asarray(forecast["matches"])
    _require(safe.dtype == matches.dtype == bool and safe.shape == (n,) and matches.shape == (n, 3),
             "invalid chemical eligibility fields")
    _require(np.array_equal(safe, ~matches.any(1)), "inconsistent chemical eligibility")
    return {"legacy": legacy, "safe": safe}


def _head(before, revised, allowed):
    # Stable insertion also handles a missing head and noncontiguous eligible positions.
    fixed = revised.copy()
    for i in range(len(before)):
        positions = np.flatnonzero(allowed[before[i]])
        if not len(positions):
            continue
        first = before[i, positions[0]]
        values = revised[i, positions]
        if values[0] != first:
            fixed[i, positions[0]] = first
            fixed[i, positions[1:]] = values[values != first][:len(positions) - 1]
    return fixed


def _merge(panel, body, out, active, rule, packet, index):
    for name, array in out.items():
        selected = np.flatnonzero(active[name][index] & packet["safe"])
        if not len(selected):
            continue
        rows = index[selected]
        before = array[rows]
        part = {k: v[selected] for k, v in packet.items()}
        revised = panel.replace(before.copy(), body[rows], part)
        revised = _order(revised, len(rows))
        allowed = panel.compatible
        if rule != "protected":
            revised = _head(before, revised, allowed)
        revised = _order(revised, len(rows))
        freeze = ~allowed[before]
        _require(np.array_equal(before[freeze], revised[freeze])
                 and np.array_equal(allowed[before], allowed[revised]), "changed protected slots")
        array[rows] = revised
    return out


def apply(panel, refine, orders, forecast, *, rule="whole_head", eligible=None):
    """Use the aligned forecast from panel.predict for the same molecule order."""
    body, out, active = _inputs(panel, refine, orders, rule, eligible)
    packet = _packet(panel, forecast, len(body))
    return _merge(panel, body, out, active, rule, packet, np.arange(len(body)))


def predict(panel, smiles, packed, graph, text, refine, orders, *, rule="whole_head", eligible=None):
    """Compute a temporal forecast once for the union of eligible submitted rows."""
    body, out, active = _inputs(panel, refine, orders, rule, eligible)
    lines = [smiles] if isinstance(smiles, str) else list(smiles)
    n = len(body)
    _require(len(lines) == n and all(isinstance(s, str) and s.strip() for s in lines),
             "one standardized molecule per row required")
    x, g, l = np.asarray(packed), np.asarray(graph), np.asarray(text)
    _require(x.shape == (n, 5, 256) and x.dtype == np.uint8, "invalid fingerprints")
    _require(g.shape == (n, 2048) and l.shape == (n, 768)
             and np.isfinite(g).all() and np.isfinite(l).all(), "invalid encoder states")
    index = np.flatnonzero(np.logical_or.reduce(list(active.values())))
    if not len(index):
        return out
    raw = panel.predict(x[index], g[index], l[index], smiles=[lines[i] for i in index])
    packet = _packet(panel, raw, len(index))
    return _merge(panel, body, out, active, rule, packet, index)

