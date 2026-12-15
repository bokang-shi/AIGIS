"""Combine verified compact and paired predictions on one aligned protein index."""

from __future__ import annotations

import numpy as np

from ._molecule import clean_smiles, fingerprints

ENDPOINTS = ("affinity", "inhibition")


def combine(
    scores, ranks, covered, closest, evidence, peaks, supported, positive, weak
):
    """Return each branch's contribution and the leading endpoint for every protein.

    Ranks and scores have shape (..., proteins). A zero rank means that the
    compact search did not nominate that protein for this molecule. The fixed
    coverage mask also distinguishes proteins that it could never nominate.
    """
    # Each compact ensemble score is standardised within the molecule. Keep
    # the margin as well as the rank when putting it on a positive scale.
    compact = np.exp(0.5 * (scores - 6.5)) / np.sqrt(np.maximum(ranks, 1))
    active = evidence[..., 0, :]
    utility = evidence[..., 1, :]
    risk = np.maximum(active - utility, 0.0) / np.maximum(active, 1e-25)
    adjusted = active / (1 + 3 * risk)
    # Below the first three compact calls, discount a closer weak neighbour
    # only to the extent that both readouts also indicate weak activity.
    agreement = np.minimum(np.where(supported, risk, 0.0).min(axis=-2), 2.0)
    excess = np.clip(weak - positive, 0, 0.25) * np.clip((weak - 0.45) / 0.55, 0, 1)
    compact *= np.exp(-24 * excess * agreement * (ranks > 3))
    compact = np.where(ranks > 0, 0.9 * compact, 0.0)
    proximity = 4 * (peaks - closest) + 2 * (0.65 - closest)
    weights = np.exp(np.clip(proximity, -6, 3))
    # The compact score already includes affinity evidence.
    weights[..., 0] *= 0.5
    votes = np.where(supported, adjusted * weights[..., None], 0.0)
    a, i = votes[..., 0, :], votes[..., 1, :]
    joint = np.maximum(a, i) + 0.25 * np.minimum(a, i)
    # A missing compact head carries no negative evidence.
    paired = np.where(covered, 0.1 * joint, joint)
    return compact, paired, i > a


def select(scores, index, k):
    """Keep the supported predictions only. Resolve ties by stable protein ID."""
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite integrated scores.")
    candidates = np.flatnonzero(scores > 0)
    order = np.lexsort((index[candidates], -scores[candidates]))
    return candidates[order[:k]]


class IntegratedGeneral:
    """Use the loaded clients, without copies of the two libraries or a third bundle."""

    def __init__(self, compact, transfer):
        self.compact = compact
        self.transfer = transfer
        bank = compact._model
        net = transfer._model
        if not (
            np.array_equal(bank.db.global_index, net.global_index)
            and np.array_equal(bank.db.accession, net.accession)
        ):
            raise ValueError("Compact and paired protein indices do not match.")
        self.covered = np.zeros(net.n, bool)
        self.covered[bank.axis] = True
        self.records = np.logical_or.reduce(
            [net.adaptive[name].counts.sum(0) > 0 for name in ENDPOINTS]
        )

    def predict(self, smiles: str, top_k: int = 10) -> dict:
        if type(top_k) is not int or not 1 <= top_k <= len(self.covered):
            raise ValueError(
                "top_k must be a positive integer within the protein index."
            )
        text = clean_smiles(smiles)
        with self.compact._threads(limits=1, user_api="blas"):
            return self._predict(text, top_k)

    def predict_many(self, smiles, top_k=10):
        if isinstance(smiles, str):
            raise TypeError("Pass an iterable of SMILES strings or use predict.")
        out = []
        for j, text in enumerate(smiles, 1):
            try:
                out.append(self.predict(text, top_k=top_k))
            except ValueError as exc:
                raise ValueError(f"Input {j}: {exc}") from exc
        if not out:
            raise ValueError("No molecules supplied.")
        return out

    def _predict(self, text, k):
        bank, net = self.compact._model, self.transfer._model
        ids, features, raw, ranked, info = bank.predict(
            text, top=net.n, return_data=True
        )
        if not self.covered[ids].all():
            raise ValueError("Unexpected target outside the compact index.")
        compact_score = np.zeros(net.n, np.float32)
        compact_score[ids] = raw
        compact_rank = np.zeros(net.n, np.float32)
        compact_rank[ranked] = np.arange(1, len(ranked) + 1)
        query = fingerprints(text)
        refs = {key: net.banks[key].lookup(query) for key in ENDPOINTS}
        peaks = np.array([refs[key][1].max() for key in ENDPOINTS], np.float32)
        if peaks.max() <= 0:
            raise ValueError("No shared fingerprint features in the paired references.")
        result = [net.score_endpoint(query, refs, key) for key in ENDPOINTS]
        support = []
        for _, _, mass, moved in result:
            # With no paired records, require a query donor AND a change in
            # the fitted network's logits when messages are switched on.
            linked = (net.graph[mass > 0] > 0).any(axis=(0, 2))
            support.append(self.records | (linked & moved))
        closest = np.asarray([info["max_joint"]], np.float32)

        positive = np.asarray(info["best_positive"], np.float32)
        weak = np.asarray(info["best_weak"], np.float32)

        def fuse(branch, mask):
            pairs = np.asarray([row[branch][:2] for row in result], np.float32)
            return combine(
                compact_score,
                compact_rank,
                self.covered,
                closest,
                pairs,
                peaks,
                mask,
                positive,
                weak,
            )

        direct, transferred, prefer_i = fuse(0, np.asarray(support))
        scores = direct + transferred
        selected = select(scores, net.global_index, k)
        _, no_links, _ = fuse(1, self.records)
        off = select(direct + no_links, net.global_index, k)
        off_rank = {t: j for j, t in enumerate(off, 1)}
        features_for = {t: row for t, row in zip(ids, features)}
        db = bank.db
        targets = []
        for rank, t in enumerate(selected, 1):
            row = features_for.get(t)
            endpoint = int(prefer_i[t])
            source = net.strongest_source(t, result[endpoint][2])
            evidence = {
                name: net.banks[name].evidence(t, refs[name][1]) for name in ENDPOINTS
            }
            has_compact = bool(db.labs.count[t] or db.weak.count[t])
            has_records = has_compact or bool(self.records[t])

            def feature(key, row=row):
                return float(row[bank.feat_index[key]]) if row is not None else None

            targets.append(
                {
                    "rank": rank,
                    "symbol": str(net.symbol[t]),
                    "accession": str(net.accession[t]),
                    "chembl_target_id": str(net.chembl[t]),
                    "score": float(scores[t]),
                    "compact_eligible": bool(self.covered[t]),
                    "compact_rank": int(compact_rank[t]) or None,
                    "compact_contribution": float(direct[t]),
                    "paired_contribution": float(transferred[t]),
                    "leading_endpoint": ENDPOINTS[endpoint] if transferred[t] else None,
                    "rank_without_messages": off_rank.get(t),
                    "has_ligand_records": has_records,
                    "paired_ligand_records": bool(self.records[t]),
                    "strongest_link": source,
                    "evidence": evidence,
                    "neural_addition": bool(feature("V_added"))
                    if row is not None
                    else None,
                    "affinity_evidence": feature("A_joint_vote"),
                    "alternative_study_evidence": feature("D_alt"),
                    "affinity_positive_count": int(db.labs.count[t]),
                    "affinity_weak_count": int(db.weak.count[t]),
                    "affinity_positive_similarity": (
                        float(info["best_positive"][t]) if db.labs.count[t] else None
                    ),
                    "affinity_weak_similarity": (
                        float(info["best_weak"][t]) if db.weak.count[t] else None
                    ),
                }
            )
        return {
            "model": "AIGIS integrated General",
            "integration": "integrated",
            "bundle": self.compact.info["bundle"]
            + " / "
            + self.transfer.info["bundle"],
            "score_type": "relative general evidence",
            "reference_view": db.view,
            "paired_reference_view": self.transfer.info["reference_view"],
            "candidate_count": int(np.count_nonzero(scores > 0)),
            "compact_candidate_count": len(ids),
            "candidate_universe_size": net.n,
            "protein_index_size": net.n,
            "requested_targets": k,
            "disconnected_input": "." in text,
            "closest_joint_similarity": float(max(closest[0], peaks.max())),
            "same_morgan2_as_reference": bool(
                info["max_r2"] >= 1 or any(r[2] for r in refs.values())
            ),
            "study_estimate": int(info["study"]),
            "study_score": float(info["study_confidence"]),
            "output": "General ranking using compact, affinity and inhibition evidence. Scores are relative to this molecule.",
            "targets": targets,
        }
