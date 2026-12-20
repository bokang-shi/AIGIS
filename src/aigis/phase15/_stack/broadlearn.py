"""Fit correction and listwise models on late-publication scaffolds from ChEMBL 34."""

from .broadbank import PUB
import numpy as np


def features(names, mode):
    def wanted(n):
        if mode == "bio":
            return True
        if mode in ("publication", "strength", "basis"):
            if n.startswith("protein_"):
                return False
            if mode == "publication" and n.startswith("dose_"):
                return False
            if mode == "strength" and n.startswith("study_"):
                return False
            if mode == "basis" and n.startswith(("bio_", "observed_")):
                return False
            return True
        if n.startswith("protein_"):
            return False
        if mode == "noseries":
            return not n.startswith("series_")
        if mode == "simple":
            return n in [
                "neural",
                "knn_local",
                "knn_peak",
                "prior_count",
                "knn_hybrid",
                "prediction_order",
                "neural_logdev",
                "oddsdiff",
                "prior_weak",
                "margin",
                "similar_0",
                "similar_192",
                "cross",
                "effective_local",
                "effective_deep",
            ]
        graph = n.startswith(("bio_", "observed_"))
        obs = n in (
            "occ",
            "obs_logratio",
            "occ_composite",
            "margin",
            "margin_std",
            "prior_rate",
            "prior_weak",
        ) or n.startswith("w_")
        if mode == "base":
            return not graph and not obs
        if mode == "assay":
            return not graph
        if mode == "all":
            return True
        if mode == "simplecontext":
            return not n.startswith(("scope_", "era_", "support_"))
        if mode == "noscope":
            return not n.startswith("era_")
        if mode == "reduced":
            return not (n.startswith(("prior_", "era_")) or n in ("human", "single"))
        if mode == "chemical":
            return (
                not graph
                and not obs
                and not n.startswith(("scope_", "era_", "support_", "prior_"))
            )
        if mode == "positive":
            return not n.startswith("observed_")
        raise KeyError(mode)

    return np.array([i for i, n in enumerate(names) if wanted(n)])


def plan(key):
    p = dict(
        features="all",
        objective="binary",
        rate=0.082,
        leaves=26,
        reg=5.0,
        depth=-1,
        size=95,
        exponent=0.6,
        top=38,
        checks=[60, 120, 210],
        init=False,
    )
    if key == "small":
        p.update(features="simple", leaves=15, rate=0.09)
    elif key == "bio":
        p.update(features="bio")
    elif key == "noseries":
        p.update(features="noseries")
    elif key == "noedges":
        p.update(features="assay")
    elif key == "plain":
        p.update(features="base")
    elif key == "whole":
        pass
    elif key == "lean":
        p.update(features="positive", leaves=20)
    elif key == "occ":
        p.update(exponent=0.0, leaves=32)
    elif key == "shift":
        p.update(init=True, rate=0.06, leaves=25, exponent=0.85)
    elif key == "gain":
        p.update(objective="lambdarank", rate=0.062, leaves=21, exponent=0.0, top=32)
    elif key == "xe":
        p.update(objective="rank_xendcg", rate=0.072, leaves=21, exponent=0.0, top=40)
    elif key in ("long", "node", "timeless", "neutral", "reduced", "chemical"):
        family = dict(
            long="all",
            node="assay",
            timeless="noscope",
            neutral="simplecontext",
            reduced="reduced",
            chemical="chemical",
        )
        p.update(
            features=family[key],
            rate=0.079,
            leaves=55,
            size=49,
            reg=4.0,
            top=27,
            checks=[175, 325, 550, 745],
        )
    elif key in ("ultra", "warm", "proto"):
        p.update(
            rate=0.071,
            leaves=95,
            size=29,
            reg=3.2,
            top=23,
            checks=[525, 875, 1200],
            init=key == "warm",
        )
        if key == "warm":
            p.update(top=32, reg=6.0, leaves=76, exponent=0.8)
        if key == "proto":
            p.update(
                features="bio",
                leaves=55,
                size=49,
                reg=4.0,
                rate=0.079,
                top=27,
                checks=[175, 325, 550, 745],
            )
    elif key in (
        "grow",
        "leaner",
        "gdeep",
        "gnoedge",
        "gactive",
        "gprot",
        "gfix",
        "gpositive",
        "gsmall",
        "recent",
        "gentry",
        "gpair",
    ):
        feat = {
            "gnoedge": "assay",
            "gactive": "base",
            "gprot": "bio",
            "gpositive": "chemical",
            "gsmall": "simple",
            "gentry": "noscope",
        }.get(key, "all")
        p.update(
            features=feat,
            rate=0.079,
            leaves=55,
            size=49,
            reg=4.0,
            top=23,
            checks=[260, 535, 775, 1125],
        )
        if key == "gdeep":
            p.update(
                leaves=122,
                size=31,
                reg=3.0,
                top=18,
                rate=0.073,
                checks=[270, 490, 760, 1000],
            )
        if key == "gpair":
            p.update(
                objective="lambdarank",
                rate=0.075,
                leaves=55,
                size=49,
                reg=3.8,
                top=22,
                exponent=0.16,
                init=True,
                checks=[160, 340, 570, 795],
            )
        if key == "gfix":
            p.update(leaves=74, reg=4.0, init=True, exponent=0.79)
        if key == "recent":
            p.update(rate=0.077, leaves=74, size=36, reg=3.5, exponent=0.9, top=20)
        if key == "leaner":
            p.update(
                top=11, leaves=60, exponent=0.4, reg=3.0, checks=[175, 400, 610, 830]
            )
    elif key == "ranker":
        p.update(
            objective="lambdarank",
            rate=0.074,
            leaves=38,
            size=60,
            reg=3.0,
            top=29,
            checks=[150, 290, 535],
            exponent=0.15,
            init=True,
        )
    elif key == "care":
        p.update(
            rate=0.062,
            leaves=49,
            size=80,
            reg=10.0,
            top=24,
            checks=[170, 300, 510],
            exponent=0.8,
            init=True,
        )
    elif key == "extra":
        p.update(
            rate=0.091,
            leaves=76,
            size=25,
            reg=3.0,
            top=18,
            checks=[190, 385, 605],
            exponent=0.38,
        )
    elif key == "deep":
        p.update(rate=0.059, leaves=45, size=60, reg=8.0, checks=[95, 185, 295])
    elif key == "limit":
        p.update(rate=0.073, leaves=12, size=220, exponent=1.0, checks=[75, 150, 265])
    elif key == "pair":
        p.update(
            objective="lambdarank",
            rate=0.082,
            leaves=23,
            exponent=0.6,
            top=52,
            init=True,
        )
    elif key in (
        "spaper",
        "sdose",
        "ssource",
        "sbio",
        "sdeep",
        "sbase",
        "slate",
        "sboost",
        "searly",
    ):
        f = dict(spaper="publication", sdose="strength", sbio="bio", sbase="basis").get(
            key, "all"
        )
        p.update(plan("grow"))
        p["features"] = f
        if key == "sdeep":
            p.update(plan("gdeep"))
        if key == "slate":
            p.update(
                rate=0.055,
                leaves=110,
                size=32,
                reg=3.0,
                init=True,
                top=20,
                checks=[300, 650, 950, 1300],
            )
        if key == "sboost":
            p.update(
                features="bio",
                rate=0.055,
                leaves=195,
                size=23,
                reg=3.5,
                top=16,
                checks=[250, 570, 885, 1225],
            )
        if key == "searly":
            p.update(
                features="all",
                rate=0.092,
                leaves=45,
                size=42,
                reg=4.0,
                top=19,
                checks=[240, 500, 760],
            )
    else:
        raise ValueError(key)
    return p


def initial(z, names):
    ix = names.index("knn_hybrid")
    return np.log(z[:, :, ix].clip(1.0e-20)).astype("f")


def forecast(model, opt, x, ns, steps, threads=3):
    p = plan(opt)
    j = features(ns, p["features"])
    z = np.empty((len(steps), len(x), x.shape[1]), "f")
    assert model.feature_name() == [str(ns[k]) for k in j]
    for i in range(0, len(x), 512):
        u = x[i : i + 512]
        a = np.take(u, j, 2).reshape(-1, len(j))
        offset = initial(u, ns) if p["init"] else 0.0
        # Only new trees need to be applied at each checkpoint.
        start = 0
        v = offset
        for k, m in enumerate(steps):
            v = v + model.predict(
                a,
                raw_score=True,
                start_iteration=start,
                num_iteration=m - start,
                num_threads=threads,
            ).reshape(u.shape[:2])
            z[k, i : i + len(u)] = v
            start = m
    return z


def root(cache):
    a = PUB / "ranker" / cache
    return a
