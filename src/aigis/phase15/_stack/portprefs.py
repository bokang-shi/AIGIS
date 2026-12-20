"""A portable screen-informed evidence scorer. Fit Bradley–Terry on active"""

from .portbank import PORT
from scipy.special import expit
import numpy as np

PAIR = PORT / "correction"


def descriptors(k, values, cols, axis="full"):
    shape = values.shape[:-1]
    n = {s: i for i, s in enumerate(cols)}

    def a(s):
        return values[..., n[s]]

    def clip(x):
        return np.clip(x, -5.0, 5.0)

    out = {}
    m = a("m_center")
    w = a("m_weak")
    art = a("m_aff")
    ic = a("m_inh")
    out.update(
        active=np.maximum(m, -15.0),
        broad=clip(a("m_broad") - m),
        seen=clip(0.5 * np.logaddexp(a("m_occa") * 2, a("m_occi") * 2) - m),
        weak=clip(w - m),
        weakrel=expit(w - m),
        peak=clip(np.maximum(art, ic) - m),
        both=clip(np.minimum(art, ic) - m),
        aff=clip(art - m),
        inh=clip(ic - m),
        ra=clip(a("m_ra")),
        ri=clip(a("m_ri")),
        rt=expit(a("m_ra")) + expit(a("m_ri")),
    )
    for s in ("wa", "wi", "occa", "occi"):
        out[s] = clip(a("m_" + s) - m)
    for j in range(5):
        out["p" + str(j)] = a("p_n" + str(j))
    out["prior"] = clip(a("p_base"))
    out["relevance"] = clip(m + 7.0)
    out["mass"] = clip(m + 3.0)
    if k == "expand":
        for s in ("avg", "weak", "broad", "aff", "inh"):
            out["x_" + s] = clip(a("x_" + s))
    if axis not in ("net", "plain"):
        for src in "BCP" if k == "expand" else "BC":
            out[src + "_peak"] = a(src + "_peak")
            for key in ("soft", "hard", "count", "rank"):
                out[src + key] = np.log1p(a(src + "_" + key) * 5.0)
            if src != "B":
                out[src + "_wpeak"] = a(src + "_wpeak")
                for key in ("wsoft", "whard"):
                    out[src + key] = np.log1p(5 * a(src + "_" + key))
                for key in ("contrast", "ki", "ic"):
                    out[src + key] = a(src + "_" + key)
        out["smooth"] = np.log1p(150 * a("l_soft"))
        out["soft_residual"] = clip(np.log(a("l_soft") + 0.0001) - m)
        out["sharp"] = np.log1p(150 * a("l_sharp"))
        out["initial"] = clip(a("l_initial") - m)
        out["local_negative"] = clip(a("l_pressure") - m)
        out["conflict"] = a("l_agree")
    if axis in ("full", "global"):
        for key in ("h", "f"):
            for b in ("drug", "weak", "local", "low"):
                out[key + b] = np.log1p(80 * a(key + "_" + b + "a"))
                out[key + b + "sum"] = np.log1p(80 * a(key + "_" + b + "s"))
            for b in ("pos", "neg", "adv"):
                out[key + b] = a(key + "_" + b)
            out[key + "novel"] = np.log1p(150 * a(key + "_novel"))
    if axis in ("full", "molecule"):
        sharpness = expit(1.1 * (3 - a("mspread_m_center")))
        confidence = expit(0.84 * (m + 4.6))
        close = expit(12.0 * (a("l_any") - 0.48))
        for name in (
            "active",
            "broad",
            "weakrel",
            "ra",
            "ri",
            "peak",
            "prior",
            "p4",
            "smooth",
            "initial",
            "local_negative",
            "hadv",
            "fadv",
            "hdrug",
            "fdrug",
            "conflict",
        ):
            if name not in out:
                continue
            r = out[name]
            if name == "active":
                r = clip(m + 6.0)
            out[name + "*cand"] = r * confidence
            out[name + "*query"] = r * sharpness
            out[name + "*local"] = r * close
    return np.stack(list(out.values()), -1).astype("f"), list(out)
