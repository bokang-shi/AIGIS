"""Exact per-request molecular reuse for an accelerated established worker.

Identity screening, component ownership and the final vote use the full
request. No data survive the call. A fingerprint shared by unequal chemical
keys is deliberately left uncompressed, even for the ridge and signed search.
"""
from __future__ import annotations

import copy
import weakref
from types import SimpleNamespace

import numpy as np


def _eligible(smiles, fp, raw, neutral, positions):
    """Index one-to-one chemistry and descriptor matches among the released rows."""
    if (not 1 <= len(smiles) <= 512 or fp.shape != (len(smiles), 5, 256)
            or fp.dtype != np.uint8 or raw.shape != (len(smiles),)
            or neutral.shape != raw.shape or raw.dtype.kind not in "SU"
            or neutral.dtype.kind not in "SU"):
        raise ValueError("Unaligned established molecular inputs.")
    keys, repeated, ambiguous = {}, set(), set()
    for index in positions:
        signature = (smiles[index], raw[index].tobytes(), neutral[index].tobytes())
        packed = fp[index].tobytes()
        if packed in keys:
            if keys[packed] == signature:
                repeated.add(packed)
            else:
                ambiguous.add(packed)
        else:
            keys[packed] = signature
    return repeated - ambiguous


def _partition(fp, eligible, mask=None):
    """Preserve first occurrences. Selective reuse additionally requires the same search mask."""
    addresses = {}
    first, inverse = [], []
    if mask is not None and (mask.shape != (len(fp), 2117) or mask.dtype != bool):
        raise ValueError("Unaligned Selective search.")
    for i, value in enumerate(fp):
        packed = value.tobytes()
        key = (packed, None if mask is None else mask[i].tobytes()) if packed in eligible else i
        if key not in addresses:
            addresses[key] = len(first)
            first.append(i)
        inverse.append(addresses[key])
    return np.asarray(first, dtype=np.intp), np.asarray(inverse, dtype=np.intp)


def _primary(original, eligible):
    # The original ranker still builds every per-query panel, with its original
    # batch boundaries. Only its six exact ridge products reuse identical rows.
    view = copy.copy(original)

    def average(fp):
        first, inverse = _partition(fp, eligible)
        if len(first) == len(fp):
            return original.average(fp)
        estimate, summary = original.average(fp[first])
        return estimate[inverse], summary

    view.average = average
    return view


def _scanner(original, eligible):
    def similarities(fp, mask):
        first, inverse = _partition(fp, eligible, mask)
        if len(first) == len(fp):
            return original.similarities(fp, mask)
        return [z[inverse] for z in original.similarities(fp[first], mask[first])]

    return SimpleNamespace(similarities=similarities)


def prepare(models, request):
    """Create an isolated request view. Keep every part of the resident worker read-only."""
    from .acceleration import _Resident
    if (not isinstance(models.primary, _Resident) or request.coverage != "established"
            or request.response or len(request.smiles) != request.size):
        raise ValueError("Repeated-row reuse requires an accelerated established CPU worker.")
    # The common all-distinct case is an exact pass-through, without another scan.
    if len(set(request.smiles)) == request.size:
        return models
    source = models.molecule
    view = copy.copy(models)
    view.molecule = copy.copy(source)
    target = weakref.ref(view)

    def offer(fp, raw, neutral, clear, *, role="mean", batch=16):
        if role != "mean" or batch != 16 or len(fp) != request.size:
            raise ValueError("Unexpected repeated-row request.")
        allowed = source.scanner.authorize(fp, clear)
        owner, use, representatives = models.app.origin.aliases.canonical(raw, neutral, fp, allowed)
        if (use & ~allowed).any():
            raise ValueError("Invalid repeated-row clearance.")
        positions = np.flatnonzero(use)
        eligible = _eligible(request.smiles, fp, raw, neutral, positions)
        if not eligible:
            return source.offer(fp, raw, neutral, clear, role=role, batch=batch)
        first, inverse = _partition(fp[positions], eligible)
        chosen = positions[first]
        f = source.offer(fp[chosen], raw[chosen], neutral[chosen], clear[chosen], role=role, batch=batch)
        if not f.use.all() or not np.array_equal(f.positions, np.arange(len(first))):
            raise ValueError("Identity clearance changed after grouping.")
        f.use, f.positions = use, positions
        f.owner, f.representatives = owner, representatives
        f.fp, f.raw, f.neutral = fp[positions], raw[positions], neutral[positions]
        f.head = {k: v[inverse] for k, v in f.head.items()}
        f.posterior = f.posterior[inverse]
        local = target()
        if local is None:
            raise RuntimeError("Expired repeated-row request.")
        local.primary = _primary(models.primary, eligible)
        if request.objective == "selective":
            local.scanner = _scanner(models.scanner, eligible)
        return f

    view.molecule.offer = offer
    return view
