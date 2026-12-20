"""Apply a trained ligand-transfer gate to additional proteins from sequence and links."""

from __future__ import annotations

import numpy as np
import torch
from scipy.sparse import csr_matrix

from .candidate_order import labelled_votes, raw_inputs
from .inductive_head import dose_code, encode, unit


def views(raw, weights):
    r = np.asarray(raw, "f")
    if r.ndim != 2 or r.shape[1] != 384 or not np.isfinite(r).all():
        raise ValueError("Expected projected graph and language vectors")
    y = [encode(r, weights, f"m{i}_") for i in range(2)]
    return {
        "chemical": dose_code(r, weights)[:, :-1].copy(),
        "profile": unit(np.column_stack([v[:, 0] for v in y])),
        "response": unit(np.column_stack([v[:, 1] for v in y])),
    }


def streaming_neighbours(raw, weights, fragments, k=10):
    """CPU cosine lookup for new chemistry, using contiguous library chunks.

    Each chunk has a Boolean eligibility mask. Excluded references are never nominated.
    """
    x = views(raw, weights)
    n = len(raw)
    val = {a: np.full((n, k), -np.inf, "f") for a in x}
    pos = {a: np.full((n, k), -1, "i8") for a in x}
    end = 0
    for history, enabled in fragments:
        if (
            np.asarray(enabled).shape != (len(history),)
            or np.asarray(enabled).dtype != bool
        ):
            raise ValueError("Need a Boolean reference eligibility mask")
        ids = np.flatnonzero(enabled)
        if len(ids):
            y = views(history[ids], weights)
            for key, q in x.items():
                s = np.column_stack([val[key], q @ y[key].T])
                j = np.column_stack(
                    [pos[key], np.broadcast_to(end + ids, (n, len(ids)))]
                )
                ix = np.argsort(-s.astype("f8") + j * 1.0e-15, axis=1, kind="stable")[
                    :, :k
                ]
                val[key] = np.take_along_axis(s, ix, 1)
                pos[key] = np.take_along_axis(j, ix, 1)
        end += len(history)
    if any(np.any(j < 0) for j in pos.values()):
        raise ValueError("Insufficient eligible historical ligands")
    return dict(val, **{k + "_ids": v for k, v in pos.items()})


class UnseenCandidates:
    """Score one or many proteins independently, without a catalogue membership test."""

    def __init__(self, representation, gate, library, donor_response):
        self.rep = representation
        self.gate = gate.eval()
        self.library = library
        self.donor_response = np.asarray(donor_response, "f")
        if self.donor_response.shape != representation.donor.shape:
            raise ValueError(
                "The response code must have the same ordered donor axis as the exposure code"
            )

    @torch.inference_mode()
    def predict(self, raw, neighbours, esm, links, overlap):
        """Use one vector per ligand, one sequence vector per target, no receptor outcomes."""
        codes = self.rep.query(raw)
        w = self.rep.relation(links, overlap)
        direct = self.rep.protein(esm)[:, 1]
        transported = w @ self.rep.donor
        if direct.shape != transported.shape:
            raise ValueError("Recipient axes disagree")
        response = codes[:, 1] @ direct.T
        linked = codes[:, 1] @ (w @ self.donor_response).T
        field = codes[:, 0] @ transported.T + 0.30 * response
        near, votes = labelled_votes(self.library, neighbours, csr_matrix(w))
        side = np.zeros((len(w), 16), "f")
        side[:, 8] = np.sqrt((w * w).sum(1))
        side[:, 9] = np.asarray(links["seq"]).max(1)
        side[:, 10] = np.asarray(links["esm"]).max(1)
        side[:, 15] = overlap
        obs = raw_inputs(*map(torch.from_numpy, (field, response, linked)), votes)
        m = torch.from_numpy(side)[None, None].expand(len(raw), 1, -1, -1)
        z, logits = self.gate(obs[:, None], m, torch.from_numpy(near))
        return {
            "field": field,
            "conditional": response,
            "local": z[:, 0].numpy(),
            "gates": logits[:, 0].numpy(),
        }
