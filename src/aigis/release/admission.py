"""Shared admission ledger for the established target axis.

The learned molecular and protein stack contributes an ordering of accessions,
never a probability. The native panel supplies comparable molecular support,
identity clearance and the 38 challengers for the measured-weak screen.
"""
from __future__ import annotations

from dataclasses import replace
import os
import time

from research.phase20.interface import digest, encode

from .provider import admission_method

MAX_LEARNED = 160
REUSE_SECONDS = 1800


def startup_budget():
    """Fix feasibility once per session, independently of strategy, objective or annotation."""
    import ctypes
    # The pinned molecular encoder requires 6.8 GiB free after interpreter startup.
    if os.name != "nt":
        return True
    buf = (ctypes.c_uint64 * 8)()
    buf[0] = ctypes.sizeof(buf)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(buf)):
        raise OSError("Cannot check available physical memory.")
    return buf[2] >= 7.25 * 2**30


def model_input(payload):
    """The admission prior never sees the requested endpoint or ranking objective."""
    return dict(payload, objective="balanced", response=False)


class Admission:
    """Serial workspace cache. Keep only the last unlabelled admission packet in memory."""
    def __init__(self, model):
        self.model = model
        self.ready = startup_budget()
        self.last = None

    def expire(self):
        cached = self.last
        if cached and time.monotonic() - cached[0] >= REUSE_SECONDS and self.last is cached:
            self.last = None

    def __call__(self, payload, req, notify=lambda _: None):
        if req.coverage != "established":
            raise ValueError("The established prior cannot supply another protein axis.")
        self.model.check()
        if req.size > MAX_LEARNED:
            return {"basis": "library_size"}
        if not self.ready:
            notify("Using calibrated molecular evidence because of available memory at startup")
            return {"basis": "memory_budget"}
        molecular = model_input(payload)
        key = digest(encode(molecular))
        self.expire()
        cached = self.last
        if cached and cached[1] == key:
            return cached[2]
        # Reuse the parsed rows and canonical SMILES. An identity match in
        # another Independent row must never switch off this molecule's prior.
        base = replace(req, objective="balanced", response=False, raw_sha256=key)
        result = self.model.propose(molecular, base, notify=notify, allow_overlap=True)
        if result is None:
            if req.mode != "Independent Prediction" or req.size == 1:
                return {"basis": "identity_screen"}
            from .local_specialist import HISTORY_PATH, overlap
            rejected = set(overlap(req.smiles, self.model.root / HISTORY_PATH))
            eligible = [i for i in range(req.size) if i + 1 not in rejected]
            if not eligible:
                return {"basis": "identity_screen"}
            molecular = dict(molecular, queries=[molecular["queries"][i] for i in eligible])
            base = replace(base, ids=tuple(req.ids[i] for i in eligible),
                           smiles=tuple(req.smiles[i] for i in eligible),
                           raw_sha256=digest(encode(molecular)))
            result = self.model.propose(molecular, base, notify=notify)
        packet = extract(result, base)
        if base.size != req.size:
            packet.update(subset=packet["canonical"], canonical=digest(req.tsv()))
        self.last = (time.monotonic(), key, packet)
        return packet


def extract(result, req):
    """Bind verified orders to the canonical input, library, strategy and target axis."""
    from .provider import check_historical
    check_historical(result)
    voters = result["provenance"].get("approved_voters")
    policy = admission_method(replace(req, response=False, objective="balanced"), voters)
    if (result["canonical_input_sha256"] != digest(req.tsv())
            or result["delivery"] != "historical_h"
            or result["catalogue"] != 2117 or result["coverage"] != req.coverage
            or tuple(row["query_id"] for row in result["status"]) != req.ids
            or result["provenance"]["method"] != policy):
        raise ValueError("Admission evidence does not match this request.")
    orders = {}
    for row in result["results"]:
        orders[row["query_id"]] = [t["accession"] for t in row["targets"]]
    if list(orders) != [s["query_id"] for s in result["status"] if s["state"] == "issued"]:
        raise ValueError("Admission order and eligibility disagree.")
    return dict(basis="learned", canonical=digest(req.tsv()), mode=req.mode, orders=orders,
                proof=result["provenance"]["proof_sha256"], policy=policy,
                **({"approved_voters": voters} if voters is not None else {}))


def integrate(request, positions, mapping, native, packet, *, voters=None):
    """Use accession IDs rather than positional indices. Identity guards precede voting."""
    import numpy as np
    resolved = native.copy()
    info = []
    if packet["basis"] not in {"learned", "library_size", "identity_screen", "memory_budget"}:
        raise ValueError("Unknown admission decision.")
    if packet["basis"] != "learned" and set(packet) != {"basis"}:
        raise ValueError("A declined proposal cannot supply candidate names.")
    if packet["basis"] == "learned":
        if (packet["canonical"] != digest(request.tsv()) or packet["mode"] != request.mode
                or not set(packet["orders"]) <= set(request.ids)):
            raise ValueError("Stale admission prior.")
        if request.mode == "Joint Prediction" and (
                set(packet["orders"]) != {request.ids[i] for i in positions}
                or packet.get("approved_voters", voters) != voters):
            # A different electorate cannot vote, even on rows present in both groups.
            packet = {"basis": "library_eligibility"}
    lookup = {v: k for k, v in mapping.items()}
    if len(lookup) != len(mapping):
        raise ValueError("Ambiguous target axis.")
    for j, pos in enumerate(positions):
        names = packet.get("orders", {}).get(request.ids[pos])
        if names is not None:
            if len(names) != 10 or len(set(names)) != 10 or not set(names) <= lookup.keys():
                raise ValueError("Unrecognised, repeated or incomplete admission evidence.")
            resolved[j] = [lookup[x] for x in names]
        info.append(dict(admission="learned" if names else (
            "row_eligibility" if packet["basis"] == "learned" else packet["basis"]),
            native_agreement=int(np.isin(resolved[j], native[j]).sum())))
    return resolved, info
