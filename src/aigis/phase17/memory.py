"""Molecular and assay reference transfer at inference.

The feature bank contains labelled historical molecules only. A submitted ligand
cannot affect the result of any other query. The fixed molecular expert used for
search was fitted before adding donors in the downstream calibration cohorts.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import expit, log_expit

from aigis.phase15.molecular.assets import sha256

from .calibration import blend, recipe
from .neighbours import retrieve
from .studies import advance, measured_library


def molecular_views(net, fp, graph, language, device, *, extra=False):
    """Four views: shared embedding, graph, language and target belief."""
    import torch
    from torch.nn import functional as F

    from .predictor import tensors

    with torch.inference_mode():
        x, g, valid, t, ok = tensors(fp, graph, language, device)
        common, v, mean, _, tokens, *_ = net.encode_views(x, g, valid, t, ok)
        delta = net.local(v - mean[:, None])
        heads = common[:, None] + net.c["residual"] * delta
        score = (
            torch.bmm(heads.transpose(0, 1), net.heads).transpose(0, 1).float()
            + net.bias
        )
        activity, _, response = score.chunk(2, dim=-1)[0].unbind(1)
        views = (
            F.normalize(common.float(), dim=1),
            F.normalize(g - net.mu, dim=1) * valid[:, None],
            F.normalize((t - net.text_mean) / net.text_std, dim=1) * ok[:, None],
            F.normalize(
                F.softmax(0.54 * (activity + F.logsigmoid(response)), 1).sqrt(), dim=1
            ),
        )

        if not extra:
            return views
        return (
            *views,
            F.normalize(heads[:, 2].float(), dim=1),
            F.normalize(delta[:, 2].float(), dim=1),
            F.normalize(tokens[:, 1:6].mean(1).float(), dim=1),
        )


def search(encoded, reference, *, k=32):
    """Cosine mixture on pre-output states plus Bhattacharyya similarity of predictions."""
    import torch

    if k < 22 or len(reference) != 4 or len(encoded) != 4 or k > len(reference[0]):
        raise ValueError("Invalid historical search neighbourhood")
    with torch.inference_mode():
        score = sum(
            w * (x @ y.T)
            for w, x, y in zip(
                (0.38, 0.35, 0.14, 0.13), encoded, reference, strict=True
            )
        )
        v, i = score.topk(k, dim=1)
    return i.cpu().numpy(), v.cpu().numpy()


def support(indices, sim, positive, weak, ids):
    """Narrow the kernel in dense regions of latent chemical space."""
    if indices.shape != sim.shape or len(indices) != len(ids) or indices.shape[1] < 22:
        raise ValueError("One row per query and at least 22 neighbours required")
    if not np.isfinite(sim).all() or np.any(np.diff(sim, axis=1) > 0):
        raise ValueError("Reference scores must be finite and descending")
    if (
        positive.shape != weak.shape
        or np.any(indices < 0)
        or np.any(indices >= positive.shape[0])
    ):
        raise ValueError("Unknown historical ligand")
    if ids.min() < -1 or ids.max() >= positive.shape[1]:
        raise ValueError("Unknown target")
    gap = sim[:, :1] - sim[:, 21:22]
    mass = np.exp(3.1 / (gap + 0.007) * (sim - sim[:, :1]))
    weights = (mass / mass.sum(1, keepdims=True) ** 0.64).astype("f")
    data = csr_matrix(
        (
            weights.ravel(),
            indices.ravel(),
            np.arange(len(indices) + 1) * indices.shape[1],
        ),
        shape=(len(ids), positive.shape[0]),
    )

    def read(y):
        x = data @ y
        ii = np.repeat(np.arange(len(ids)), ids.shape[1])
        out = np.asarray(x[ii, ids.clip(min=0).ravel()]).reshape(ids.shape)
        return np.where(ids >= 0, np.log1p(10.0 * out), 0.0)

    return read(positive), read(weak)


def prior(slate, article):
    """Start with the existing general/broad decision and add evidence where available."""
    f = slate.field
    if (
        article.shape != (len(slate.ids),)
        or not np.isfinite(article).all()
        or np.any((article < 0) | (article > 1))
    ):
        raise ValueError("Expected one predicted article probability per query")
    h = f("nearest")
    peak = np.maximum(f("simW"), f("simG"))
    focus = expit(19.0 * (h - peak - 0.07))
    close = expit(23.0 * (h - 0.61))
    ticket = 1.0 - article[:, None] * (1.0 - focus * close)
    positive = 1.0 - np.exp(-f("count_pos"))
    against = 1.0 - np.exp(-f("distant_neg"))
    reliability = ticket + (1.0 - ticket) * (0.26 * positive + 0.72 * against) * close
    u = np.expm1(f("local_pos").clip(0.0, 15.0))
    v = np.expm1(f("distant_pos").clip(0.0, 15.0))
    transfer = 1.275 * (h > 0.477) * np.log1p(u**0.71 * v**0.29)
    entry = f("prior") + np.maximum(0.56, reliability) * transfer
    rank = f("initial") + reliability * transfer
    return entry, rank, reliability


def decide(
    slate,
    article,
    model,
    donor,
    study,
    *,
    use_labels=True,
    use_study=True,
    use_heads=True,
):
    """Separate target admission and display order, before the quantitative dose comparison."""
    f = slate.field

    def centre(values):
        off = np.sort(-np.where(slate.valid, values, -1.0e6), 1)[:, 9:10]
        return (values + off).clip(-9.0, 12.0)

    h = f("nearest")
    sim = np.maximum(f("simW"), f("simG"))
    a, b, reliability = prior(slate, article)
    entry, rank = centre(a), centre(b)
    if use_heads:
        t, r = blend(slate, model, *recipe("independent"))
        t, r = centre(t), centre(r)
        extra = f("mol_extension") > 0.5
        backing = 1.0 - np.exp(-f("count_pos") - f("count_neg"))
        valid = reliability * expit(28.0 * (h - 0.484)) * backing
        risk = log_expit(model["conditional"].clip(-3.0, 5.0)) + 0.32
        entry = np.where(
            extra,
            t - 1.62,
            entry + 0.55 * valid * ((t - entry).clip(-3.0, 5.0) + 0.46 * risk),
        )
        rank = np.where(
            extra,
            r - 1.85,
            rank + 0.205 * valid * ((r - rank).clip(-3.0, 5.0) + 0.1 * risk),
        )
    if use_study:
        rank += advance(*study, sim[:, 0], a, b, slate.valid, weight=0.64)
    if use_labels:
        active, weak = donor
        innovation = (active - 0.36 * weak).clip(-1.85, 3.0)
        opportunity = 0.2 + 0.8 * expit(18.0 * (h - sim + 0.01))
        shift = 0.36 * opportunity * innovation
        entry = entry + shift
        rank = rank + 0.37 * opportunity * innovation
    return entry, rank


@dataclass
class Transfer:
    history: object
    net: object
    embeddings: tuple
    studies: object
    packed: np.ndarray
    device: object
    witness: object = None
    challenge: object = None
    local: object = None

    @classmethod
    def load(cls, stack, root, index, development, library, *, challenge=None):
        """Load the exact outer-training donor subset and rebuild the memory in RAM."""
        import torch

        index = Path(index)
        meta = json.loads(index.read_text(encoding="utf8"))
        learner = index.parent / meta["learner"]["file"]
        settings = json.loads(
            (learner.parent / "settings.json").read_text(encoding="utf8")
        )
        fold = meta["excluded"]
        if settings["fold"] != fold or settings["inputs"][str(fold + 6)][
            "panel"
        ] != sha256(development):
            raise ValueError(
                "The memory and the ranker were fitted on different populations"
            )
        adjusted = meta["models"].get("adjust", [])
        if adjusted:
            trained = torch.load(
                index.parent / adjusted[0]["file"],
                weights_only=True,
                map_location="cpu",
                mmap=True,
            )
            expected = trained["manifest"]["bank"].get("fingerprints")
            if expected and expected[0] != sha256(library):
                raise ValueError(
                    "Measured fingerprint library differs from the training registry"
                )
            del trained
        history = stack.history
        net = stack.models["attention"][0]
        if meta["models"]["attention"][0]["pair"] is not None:
            raise ValueError(
                "The retrieval encoder must be the historical attention expert"
            )
        with np.load(development, allow_pickle=False) as d:
            idx = np.flatnonzero(d["fold"] != fold)
            fp, graph, language = (d[k][idx] for k in ("packed", "graph", "language"))
            if not np.array_equal(history.fp, fp) or not np.array_equal(
                history.fold, d["fold"][idx]
            ):
                raise ValueError("Wrong donor axis")
        blocks = [
            molecular_views(
                net,
                fp[j : j + 384],
                graph[j : j + 384],
                language[j : j + 384],
                stack.device,
                extra=challenge is not None,
            )
            for j in range(0, len(idx), 384)
        ]
        ref = tuple(torch.cat(x, 0) for x in zip(*blocks, strict=True))
        del blocks
        packed = np.load(library, mmap_mode="r", allow_pickle=False)
        return cls(
            history,
            net,
            ref,
            measured_library(root, len(packed)),
            packed,
            stack.device,
            challenge=challenge,
        )

    def compute(self, slate, batch, graph, language, model, *, source=None):
        encoded = molecular_views(
            self.net,
            batch.fp,
            graph,
            language,
            self.device,
            extra=self.challenge is not None,
        )
        idx, sim = search(encoded[:4], self.embeddings[:4])
        chem = support(idx, sim, self.history.pos, self.history.neg, slate.ids)
        i, v = retrieve(batch.fp, self.packed, device=self.device)
        sign = self.studies.contrasts(i, v, slate.ids)
        utility = None
        if self.challenge is not None:
            from .competition import other_votes

            votes = other_votes(encoded, self.embeddings, self.history, slate.ids)
            votes["multiview"] = chem
            utility = self.challenge.utility(slate, batch.article, model, votes, sign)
        if self.local is not None:
            if self.witness is None or source is None:
                raise ValueError(
                    "Local pharmacology requires a witness and source probabilities"
                )
            scores, delta = self.local.apply(batch, slate, self.witness, source)
            pair = self.local.anchor(
                slate, batch.article, model, chem, sign, scores, delta
            )
        elif self.witness is not None:
            from .anchored import anchor_votes, live_witness

            votes = live_witness(batch, slate, self.witness)
            pair = anchor_votes(slate, batch.article, model, chem, sign, votes)
        else:
            pair = decide(slate, batch.article, model, chem, sign)
        return (*pair, utility)

    def __call__(self, slate, batch, graph, language, model):
        return self.compute(slate, batch, graph, language, model)[:2]
