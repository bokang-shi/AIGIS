"""CPU form of the paired affinity / inhibition message model.

Array ordering follows the training encoder. These are frozen per-target
statistics, with a separate channel for weak measurements. Empty evidence
is never counted as an experimental negative.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.special import expit, log_expit, softmax

from .._molecule import KEYS, fingerprints
from ._adaptive import Classifier, adapt
from ._dice import DiceIndex
from ._precision import _bf16, _silu

RELATIONS = (
    "sequence",
    "family or domain",
    "functional context",
    "protein embedding",
    "structural features",
)
SCALE = np.array([5, 5, 0.3, 3, 3, 3, 3, 3, 4, 3], dtype=np.float32)


class Lane:
    """All of a library's ligand records for one response class, grouped by target."""

    def __init__(self, pairs, count):
        self.indices = pairs[:, 0]
        self.targets, self.start, self.counts = np.unique(
            pairs[:, 1], return_index=True, return_counts=True
        )
        self.target_row = np.full(count, -1, dtype=int)
        self.target_row[self.targets] = np.arange(len(self.targets))

    def summarize(self, sim, joint, mixed):
        take = self.indices
        start = self.start

        def peak(x):
            return np.maximum.reduceat(x[take], start)

        def quantize(x, scale, limit=255):
            return np.rint(np.clip(x * scale, 0, limit)) / scale

        height = peak(joint)
        ref = max(1.0e-8, height.max())
        values = joint[take]
        root24 = np.add.reduceat((values / ref) ** 24, start) ** (1 / 24) * ref
        root8 = np.add.reduceat(values**8, start) ** (1 / 8)
        return np.column_stack(
            [
                quantize(height, 65535.0, 65535),
                quantize(root24, 45000.0, 65535),
                quantize(np.log1p(self.counts.astype("f")), 23.0),
                *(quantize(peak(row), 255.0) for row in sim),
                quantize(peak(mixed), 255.0),
                quantize(root8, 142.0),
            ]
        ).astype("f")

    def support(self, t, scores, names):
        r = self.target_row[t]
        if r < 0:
            return {"ligands": 0, "closest_id": None, "similarity": None}
        ix = self.indices[self.start[r] : self.start[r] + self.counts[r]]
        best = ix[np.argmax(scores[ix])]
        return {
            "ligands": int(self.counts[r]),
            "closest_id": str(names[best]),
            "similarity": round(float(scores[best]), 6),
        }


class Reference:
    def __init__(self, path, count):
        self.count = count
        with np.load(path, allow_pickle=False) as z:
            self.names = z["molecules"]
            self.fps = [DiceIndex(z[k]) for k in KEYS]
            self.lanes = {k: Lane(z[k], count) for k in ("positive", "weak")}

    def lookup(self, query):
        s = np.array([db.scores(fp) for db, fp in zip(self.fps, query, strict=True)])
        joint = (s[0] + s[1] + s[3] + s[2]) * 0.25
        mixed = 0.70 * sum(
            w * row for w, row in zip([0.31, 0.20, 0.16, 0.18, 0.15], s)
        ) + 0.30 * s.max(0)
        v = np.zeros((self.count, 2, 10), "f")
        for j, lane in enumerate(self.lanes.values()):
            v[lane.targets, j] = lane.summarize(s, joint, mixed)
        return v, joint, bool(s[0].max() >= 1.0)

    def evidence(self, t, similarity):
        return {
            key: channel.support(t, similarity, self.names)
            for key, channel in self.lanes.items()
        }


def pack(x):
    mass = x[:, :, :2].clip(1.0e-5)
    log = np.log(mass)
    high = mass.max(0, keepdims=True)
    local = (log - np.log(high)) * 7.0
    density = ((log[:, :, 1:2] - log[:, :, :1]) * 12.0).clip(0, 5)
    other = x[:, :, 3:]
    stats = np.concatenate(
        [
            (mass - 0.33) * 5.0,
            (x[:, :, 2:3] - 3.0) * 0.5,
            local.clip(-6.0, 0.0),
            density,
            (mass - high) * 6.0,
            (other - 0.35) * 4.0,
            (other - other.max(0, keepdims=True)) * 4.0,
            (other - mass[:, :, :1]) * 5.0,
            (mass[:, :, :1] > 0.001).astype("f"),
        ],
        axis=2,
    )
    pooled = np.c_[stats.reshape(len(x), -1), (x[:, 0] - x[:, 1]) * SCALE]
    return pooled, (local[:, :, 1] * (15.0 / 7.0)).clip(-9.5)


def paired(main, secondary, is_affinity):
    x, base = pack(main)
    y, backup = pack(secondary)
    code = np.full((len(main), 1), 1.0 if is_affinity else -1.0, "f")
    contrast = ((main - secondary) * SCALE).reshape(len(main), -1)
    return np.c_[x, y, code, contrast], np.maximum(base, backup - 1.55)


def member(features, base, graph, w):
    """Send four responses through five relations, using 16 donors per query."""

    def dense(x, layer):
        return _bf16(x @ w[layer + ".weight"].T + w[layer + ".bias"])

    z = _silu(dense(_silu(dense(_bf16(features), "code.0")), "code.2"))
    u, o, c, d = dense(z, "both").T
    active = base[:, 0] + u
    measured = base.max(1) + o
    messages = np.c_[
        active, measured + log_expit(-c), measured + log_expit(c), measured + d
    ]
    messages *= w["temperature"].clip(0.1, 2.5)
    senders = np.argsort(-messages.max(1), kind="stable")[:16]
    p = softmax(messages, axis=0)[senders]
    mass = _bf16(_bf16(p.T) @ _bf16(graph[senders].reshape(len(senders), -1)))
    signal = mass.reshape(4, len(z), 5).transpose(1, 2, 0)
    extra = np.log1p(signal * np.exp(w["strength"].clip(0, 7))).reshape(len(z), 20)
    z = _bf16(z + dense(z, "bypass"))
    extra = _bf16(extra)
    direct = np.c_[active, measured, c]

    def finish(message):
        return direct + dense(_silu(dense(np.c_[z, message], "mix.0")), "mix.3")

    # A within-fit ablation, never described as a separately retrained model.
    return finish(extra), finish(np.zeros_like(extra)), senders, p.sum(1)


def decision(raw, penalty):
    active, observed, response = raw.T
    b = 0.6 * active + 0.4 * (observed + log_expit(response))
    w = softmax(observed)
    h = np.clip(w @ expit(response), 0.0001, 0.9999)
    cost = float(np.clip(penalty * np.sqrt(0.5 / h), 0.55, 1.35))
    utility = softmax(b) - cost * w * expit(-response)
    return b, utility, cost


def order(score, utility, index, k):
    """Keep exactly k by utility, then order these k by recorded-active score."""
    keep = np.lexsort((index, -utility))[:k]
    return keep[np.lexsort((index[keep], -score[keep]))]


class Engine:
    def __init__(self, root: Path):
        self.metadata = json.loads((root / "settings.json").read_text("utf-8"))
        with np.load(root / "proteins.npz", allow_pickle=False) as proteins:
            self.graph = proteins["relations"]
            self.global_index = proteins["global_index"]
            self.symbol = proteins["gene_symbol"]
            self.accession = proteins["uniprot_accession"]
            self.chembl = proteins["chembl_target_id"]
        self.n = len(self.global_index)
        self.banks = {
            name: Reference(root / filename, self.n)
            for name, filename in [("affinity", "A.npz"), ("inhibition", "I.npz")]
        }
        self.adaptive = {}
        for endpoint, cfg in self.metadata.get("adaptive", {}).items():
            counts = np.zeros((2, self.n), dtype=np.float32)
            for i, lane in enumerate(self.banks[endpoint].lanes.values()):
                counts[i, lane.targets] = lane.counts
            self.adaptive[endpoint] = Classifier(
                root / cfg["bundle"], cfg["models"], counts
            )
        self.weights = {}
        with np.load(root / "models.npz", allow_pickle=False) as z:
            for key in z.files:
                group, param = key.split("__")
                self.weights.setdefault(group, {})[param] = (
                    _bf16(z[key]) if param.endswith((".weight", ".bias")) else z[key]
                )

    def infer(self, x, y, endpoint):
        features, base = paired(x, y, endpoint == "affinity")
        voters = self.metadata["recipes"][endpoint]
        values = {
            k: member(features, base, self.graph, self.weights[k])
            for k in dict.fromkeys(voters)
        }
        raw, off = [np.mean([values[k][i] for k in voters], axis=0) for i in [0, 1]]
        messages = np.zeros(self.n)
        for k in voters:
            _, _, row, mass = values[k]
            messages[row] += mass / len(voters)
        if not (np.isfinite(raw).all() and np.isfinite(off).all()):
            raise ValueError("Nonfinite scores from the transfer model.")
        return raw, off, messages

    def strongest_source(self, i, mass):
        donor = np.flatnonzero(mass)
        link = self.graph[donor, i].astype("f")
        strength = mass[donor, None] * link
        if strength.max() <= 0:
            return None
        r, c = np.unravel_index(strength.argmax(), strength.shape)
        d = donor[r]
        return {
            "accession": str(self.accession[d]),
            "symbol": str(self.symbol[d]),
            "relation": RELATIONS[c],
            "similarity": round(float(link[r, c]), 6),
        }

    def score_endpoint(self, query, refs, endpoint):
        """Score every protein, reusing the two ligand searches across endpoints."""
        second = "affinity" if endpoint == "inhibition" else "inhibition"
        x, y = refs[endpoint][0], refs[second][0]
        z, off, mass = self.infer(x, y, endpoint)
        classifier = self.adaptive.get(endpoint)
        if classifier is None:

            def assess(raw):
                return decision(raw, self.metadata["weak_penalty"])
        else:
            cfg = self.metadata["adaptive"][endpoint]
            molecular = classifier(query)

            def assess(raw):
                return adapt(
                    raw,
                    molecular,
                    classifier.counts,
                    threshold=cfg["support"],
                    cost=cfg["cost"],
                    coefficients=self.metadata["calibration"]["coefficients"],
                )

        return assess(z), assess(off), mass, (np.abs(z - off) > 1e-6).any(axis=1)

    def predict(self, smiles, endpoint, top_k):
        query = fingerprints(smiles)
        refs = {name: lib.lookup(query) for name, lib in self.banks.items()}
        closest = float(max(row[1].max() for row in refs.values()))
        if closest <= 0.0:
            raise ValueError("No shared fingerprint features in this reference.")
        classifier = self.adaptive.get(endpoint)
        result, ablated, mass, _ = self.score_endpoint(query, refs, endpoint)
        b, utility, cost = result
        off_b, off_u, _ = ablated
        selected = order(b, utility, self.global_index, top_k)
        unlinked = order(off_b, off_u, self.global_index, top_k)
        off_ranks = {t: j for j, t in enumerate(unlinked, 1)}
        targets = []
        for j, i in enumerate(selected, 1):
            counts = {
                name: lib.evidence(i, refs[name][1]) for name, lib in self.banks.items()
            }
            any_ligand = any(
                obs["ligands"] for lib in counts.values() for obs in lib.values()
            )
            targets.append(
                {
                    "rank": j,
                    "symbol": str(self.symbol[i]),
                    "accession": str(self.accession[i]),
                    "chembl_target_id": str(self.chembl[i]),
                    "score": round(float(b[i]), 10 if classifier is not None else 6),
                    "selection_utility": float(utility[i]),
                    "rank_without_messages": off_ranks.get(i),
                    "has_ligand_records": any_ligand,
                    "evidence": counts,
                    "strongest_link": self.strongest_source(i, mass),
                }
            )
        return {
            "model": "AIGIS transfer",
            "integration": "support-weighted"
            if classifier is not None
            else "paired evidence",
            "score_type": "relative active mass"
            if classifier is not None
            else "active logit",
            "bundle": self.metadata["bundle"],
            "endpoint": endpoint,
            "candidate_count": self.n,
            "candidate_universe_size": self.n,
            "protein_index_size": self.n,
            "requested_targets": top_k,
            "reference_view": "paper_and_scaffold_excluded",
            "disconnected_input": "." in smiles,
            "closest_joint_similarity": round(closest, 5),
            "same_morgan2_as_reference": any(s[2] for s in refs.values()),
            "weak_penalty": round(cost, 6),
            "output": "Development ranking of reported targets. Scores are relative. A missing rank with messages off means outside the selected list.",
            "targets": targets,
        }
