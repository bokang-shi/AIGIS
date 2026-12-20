"""Single-pair cold response transfer through a fixed, eligible reference panel."""

from __future__ import annotations

import numpy as np

from .conditional_null import response_null


def _alignment(rows):
    x = np.asarray(rows)
    if x.ndim == 1 and x.dtype.kind in "US":
        sequences = [s.decode("ascii") if isinstance(s, bytes) else s for s in x]
        if len({len(s) for s in sequences}) != 1:
            raise ValueError("All sequences need the same aligned width.")
        x = np.asarray([list(seq) for seq in sequences])
    if x.ndim != 2 or not x.size:
        raise ValueError("Supply a nonempty residue matrix or equal-length strings.")
    if x.dtype.kind in "US":
        if (np.char.str_len(x) != 1).any():
            raise ValueError("Each matrix entry must contain exactly one residue.")
        return np.ascontiguousarray(x, dtype="S1").view("u1")
    if x.dtype.kind not in "ui" or (x < 1).any() or (x > 127).any():
        raise ValueError("Use letters or integer ASCII residue codes.")
    return x.astype(np.uint8, copy=False)


def identity(candidates, donors):
    """Cosine similarity of aligned one-hot residues, treating '-' as a gap.

    Each input has one row per protein. A single query can always be supplied
    as a length-one list of strings. Alignment is assumed, never learned here.
    """
    a = _alignment(candidates)
    b = _alignment(donors)
    if a.shape[1] != b.shape[1]:
        raise ValueError("Candidate and donor alignments need the same columns.")
    na = (a != 45).sum(1)
    nb = (b != 45).sum(1)
    if min(na.min(), nb.min()) == 0:
        raise ValueError("An all-gap sequence cannot define a prior.")
    out = np.empty((len(a), len(b)), dtype=np.float64)
    for j, x in enumerate(a):
        hits = ((b == x) & (x != 45)).sum(1)
        out[j] = hits / np.sqrt(na[j] * nb)
    return out


def link_weights(similarity, inverse_temperature=1.0):
    """Return centred donor weights for one or several candidate proteins."""
    s = np.asarray(similarity, dtype=np.float64)
    if s.ndim != 2 or not s.size or not np.isfinite(s).all():
        raise ValueError("Expected a finite candidate by donor matrix.")
    if not np.isfinite(inverse_temperature) or inverse_temperature < 0:
        raise ValueError("The inverse temperature must be finite and nonnegative.")
    z = (s - s.mean(1, keepdims=True)) / s.std(1, keepdims=True).clip(1.0e-5)
    z *= inverse_temperature
    w = np.exp(z - z.max(1, keepdims=True))
    w /= w.sum(1, keepdims=True)
    return w - 1.0 / s.shape[1]


def response_field(donors):
    """Compute raw and corrected contrasts for a single molecule.

    Supply one tuple (similarities, active, stratum) per reference receptor
    in the order of the alignment. A stratum can denote source and endpoint.
    Both active and weak evidence must be available at each receptor.
    """
    entries = [response_null(s, y, g) for s, y, g in donors]
    if not entries:
        raise ValueError("A reference panel cannot be empty.")
    raw, null, sd = np.asarray(entries).T
    return {"raw": raw, "null": null, "deviation": sd, "residual": raw - null}


def aligned_score(candidates, donors, profile, *, inverse_temperature=1.0):
    """Transfer one candidate-independent ligand profile to every candidate.

    For an [n_ligands, n_donors] input return [n_ligands, n_candidates].
    A single length-n_donors vector returns a length-n_candidates vector.
    The values are centred contrasts, not probabilities.
    """
    x = np.asarray(profile, dtype=np.float64)
    w = link_weights(identity(candidates, donors), inverse_temperature)
    if x.ndim not in (1, 2) or x.shape[-1] != w.shape[1] or not np.isfinite(x).all():
        raise ValueError("A finite profile is required in donor order.")
    return x @ w.T
