"""Private ShiftOdds training-overlap audit for the Phase XXV research build.

The optional operator index contains only signatures of the exact five packed
model inputs and accessions. Matching inputs need not be identical compounds.
This code runs at delivery, after all rank, score and eligibility decisions.
"""
from __future__ import annotations

from hashlib import sha256
import os
from pathlib import Path


INDEX_SHA256 = "cd8c6d96cc417b2997e3c3a936867bc7c83e0e859a245195c9e174e18c68447c"
INDEX_BYTES = 21_523_068
GUARD = "response_guard_sha256"
INPUT = "response_training_input"
PAIR = "response_training_pair"


def _read(value):
    path = Path(value)
    if (not path.is_absolute() or path.is_symlink() or not path.is_file()
            or path.stat().st_size != INDEX_BYTES):
        raise ValueError("Invalid response training index.")
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != INDEX_SHA256:
        raise ValueError("The response training index changed.")
    return raw


def _matches(raw, smiles):
    import numpy as np
    from research.phase19.response import chemistry

    bank = np.frombuffer(raw, dtype=[("signature", "V32"), ("protein", "S10")])
    col = bank["signature"]
    bits = chemistry.encode(smiles)
    stride = 5 * 256
    if len(bits) != len(smiles) * stride:
        raise ValueError("Unexpected response fingerprint length.")
    for i in range(0, len(bits), stride):
        code = np.void(sha256(bits[i:i + stride]).digest())
        lo, hi = col.searchsorted(code, "left"), col.searchsorted(code, "right")
        yield {k.decode("ascii") for k in bank["protein"][lo:hi]}


def apply(result, request):
    """Qualify familiar features and withhold only matching auxiliary margins."""
    source = os.environ.get("AIGIS_RESPONSE_GUARD")
    if source is None or not request.response:
        return False
    raw = _read(source)
    if GUARD in result["provenance"]:
        raise ValueError("The response training check was supplied twice.")
    result["provenance"][GUARD] = INDEX_SHA256
    rows = [row for row in result["results"] if not row["identity_alert"]]
    if rows:
        # Established may have withheld rows anywhere in the submitted batch.
        inputs = dict(zip(request.ids, request.smiles, strict=True))
        smiles = [inputs[row["query_id"]] for row in rows]
        for row, known in zip(rows, _matches(raw, smiles), strict=True):
            if not known:
                continue
            row["evidence"][INPUT] = True
            for target in row["targets"]:
                if target["accession"] not in known:
                    continue
                if target["response_status"] != "available":
                    raise ValueError("The response training index disagrees with the model axis.")
                target["evidence"][PAIR] = True
                target.update(response_status="training_pair", response_margin=None)
    return True


def check_stamp(result):
    provenance = result.get("provenance", {})
    if GUARD not in provenance:
        return False
    if not result["response"] or provenance[GUARD] != INDEX_SHA256:
        raise ValueError("Invalid response training provenance.")
    return True


def marker(item, key, enabled):
    evidence = item["evidence"]
    if key not in evidence:
        return False
    if not enabled or evidence[key] is not True:
        raise ValueError("Invalid response training evidence.")
    return True
