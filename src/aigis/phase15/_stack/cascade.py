"""Exact full-capacity rank stack shared by new queries and label-free replay.

The first stage builds the historical and enlarged candidate tables. The second
selects 32 competitors for listwise attention, then projects corrections back to
the full candidate set. Admission to the final ten and ordering are distinct.
"""

import json

import lightgbm as lgb
import numpy as np
import torch

from .. import biology, molecular
from . import (
    adaptive15,
    align15,
    backbone15,
    combine15,
    context15 as ctx,
    nominations,
    decision15 as decision,
    duel15,
    expert15,
    fuse15,
    heads15,
    hybrid15,
    ladder15,
    near15,
    poolview15,
    portfolio15,
    prospect15,
    radial,
    search15,
    transfer15,
)
from ._location import _DATA, SUPPLEMENT
from .development import portfolio


def apply_trees(models, matrix, names, threads):
    if any(booster.feature_name() != list(names) for booster in models):
        raise ValueError("Booster columns differ from the feature contract")
    return np.mean(
        [
            booster.predict(matrix, raw_score=True, num_threads=threads)
            for booster in models
        ],
        axis=0,
    ).astype("f")


class RankStack:
    """All four folds in each estimator. Cache only fitted estimators and reference features."""

    def __init__(self, threads=2, device="cuda:0", development=True):
        self.threads = threads
        self.device = device
        self.subjects = json.loads((search15.ST / "combined_inputs.json").read_text())
        self.hist = poolview15.history(False)
        self.spec = portfolio15.spec("summit")
        self.messages = prospect15.Message(adaptive15.PREF)
        self.mixer = (
            transfer15.Mixer(self.spec["sw"], self.messages.edges)
            if development
            else None
        )
        self.boosters = {}

    def forest(self, path):
        if path not in self.boosters:
            self.boosters[path] = [
                lgb.Booster(model_file=str(path / f"fold{j}.lgb")) for j in range(4)
            ]

        def predict(matrix, names):
            return apply_trees(self.boosters[path], matrix, names, self.threads)

        return predict

    @torch.inference_mode()
    def rank(self, m, q, t, h, data, evidence, bio, mol, *, development=True):
        torch.set_float32_matmul_precision("high")
        src = data["src"]
        H = {k[2:]: val for k, val in data.items() if k.startswith("H_")}
        cp, cc, ww, wc = evidence
        rad = radial.radial(cp, ww, cc, wc, q, t, src, prospect15.RADKEYS)
        fields = combine15.compose(
            self.subjects,
            q,
            t,
            h,
            src,
            {k: H[k] for k in self.subjects},
            data,
            rad,
            data,
        )
        admission, order = decision.reference(fields)
        v = dict(q=q, t=t, head=h, member=admission, order=order)
        co = self.hist[t]
        V, names = decision.fields2(fields, q, t, h, src, m, co)
        V = V.astype("f", copy=False)
        D = {}
        for key in ctx.DHEADS:
            D[key] = self.forest(decision.DEC / "stacked" / key)(V, names)
            off = decision.init(
                key, lambda name, columns=V: columns[:, names.index(name)]
            )
            if off is not None:
                D[key] += off
        del V, fields
        ix = ctx.baseline(v)
        X = ctx.bottom(v, ix, m, src, co[ix], {key: H[key] for key in ctx.BHEADS}, D)
        layer = {**X, **ctx.attention(X, t[ix], "all")}
        names = list(layer)
        A = ctx.matrix(layer, names)
        M = {
            key: self.forest(ctx.CON / key)(A, names).reshape(ix.shape)
            for key in ladder15.TAGSET
        }
        M["debate"] = M["debate"] - X["front"]
        if not np.isfinite(bio).all() or bio.shape != (len(t), 4):
            raise ValueError("Invalid biological offset panel")
        raw, pilot, hard = mol.joint(
            q, t, adapt=self.spec["adapt"] if development else None
        )
        net = self.messages.predict(X, t[ix], raw, bio, ix)
        constant = adaptive15.fixed(ladder15.arb(v, ix, H, D, M, src, bio, m, net, raw))
        more, db = {}, {}
        if development:
            more = self.mixer.predict(X, t[ix], raw, bio, ix)
            inputs = duel15.packbase(
                v, ix, X, t, src, bio, M, H, None, np.zeros(len(ix), bool), net
            )
            for tag in self.spec["duels"]:
                db[tag] = duel15.compare(
                    inputs,
                    tag,
                    np.arange(len(ix)),
                    None,
                    self.threads,
                    self.forest(duel15.DU / tag),
                )
        packet = (v, ix, X, H, D, M, src, bio, m, net, raw, pilot, more, db, constant)
        return packet, portfolio(packet, hard) if development else None


class CandidateStack:
    """Construct every head from query encodings and training-only reference banks."""

    def __init__(self, threads=2):
        self.threads = threads
        self.graph = biology.GraphNominator(_DATA)
        self.bank = {
            k: biology.packed_bank(_DATA, k) for k in ("W", "M", "B", "C", "P23")
        }
        self.origin_models = [
            lgb.Booster(model_file=str(heads15.SE / f"source_{j}.lgb"))
            for j in range(4)
        ]
        self.prior = np.load(SUPPLEMENT / "log_source_counts.npy", allow_pickle=False)
        if self.prior.shape != (4, 3):
            raise ValueError("Expected four source calibration vectors")
        self.gbt = {k: backbone15.boosting(k, "open") for k in fuse15.ARMS}
        heads = ctx.BHEADS + ["complement", "pure", "late"]
        self.upper = {k: backbone15.boosting(k, "hybrid") for k in heads}
        self.nns = backbone15.loadsets(
            fuse15.HEADS + ["generalise", "joint", "pharm", "focused"]
        )
        self.old = expert15.loadwide("all")

    @torch.inference_mode()
    def propose(self, five, m, mol):
        return nominations.process(five, m, mol.novel)

    @torch.inference_mode()
    def first(self, five, m, hits, mol, coords):
        q, t, h, sp, rare, rn, bio = coords
        torch.set_float32_matmul_precision("high")
        raw = {k: near15.evidence(q, t, bk, hits[k]) for k, bk in self.bank.items()}
        src = align15.origin(m, raw, h == 1, t[h == 1], self.origin_models, self.prior)
        graph = self.graph.predict(m, (q, t))
        gt, gn = graph["features"], graph["names"]
        mm, rank = molecular.molecular(mol, q, t)
        noise = mol.spread(q, t)
        evidence = mol.evidence(q, t)
        cp, cc, ww, wc = evidence
        ok = h <= 5
        base, bn = align15.base_feats(
            m,
            q[ok],
            t[ok],
            h[ok],
            align15.prefix(raw, ok),
            align15.prefix(sp, ok),
            gt[ok],
            gn,
            mm[ok],
            rank[ok],
            cp[ok],
            cc,
        )
        v, names = poolview15.view(m, q, t, False, raw, sp)
        full, fn = hybrid15.combine_rows(
            v,
            names,
            gt,
            gn,
            mm,
            rank,
            q,
            t,
            cp,
            cc,
            ww,
            wc,
            rare[:, :18],
            rn[:18],
            noise,
            h,
        )
        full = np.column_stack([full, rare[:, 18:]])
        fn += rn[18:]
        pred = backbone15.sets(q[ok], base, bn, self.nns)
        wt, wn = expert15.scores_w(self.old, q, t, five)
        columns = (
            "observed",
            "avg",
            "corrected",
            "response",
            "logmean",
            "uncertainty",
            "ratio",
        )
        wide = {"net_" + u: wt[:, wn.index("net_" + u)] for u in columns}
        light = backbone15.linearize(base, bn, self.gbt, self.threads)
        ol = backbone15.get_old(q, t, h, light, pred, cp, ww, cc, wc, src)
        H = backbone15.learned(full, fn, self.upper, self.threads)
        data = dict(src=src, **{"H_" + k: a for k, a in H.items()}, **ol, **wide)
        if not all(np.isfinite(x).all() for x in data.values()):
            raise ValueError("Non-finite first-stage scores")
        return data, evidence
