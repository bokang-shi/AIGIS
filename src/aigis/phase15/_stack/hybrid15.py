"""Jointly aligned candidate evidence. No evaluation labels used to construct any covariate."""

from ._location import _DATA
from ._location import _molecular
from .base15 import K
from .bridge14 import layout
from .combine import BO
from .extension15 import EX
from .learned15 import mcolumns
from .poolview15 import PVIEW
from .receptor15 import dense
from .space14 import read
import json
import numpy as np


def Molecular(model, group):
    return _molecular.Molecular(_DATA, group, model)


XROOT = K.parent / "molecular/dense"

wg = _molecular.wg


def combine_rows(v, names, g, gn, mol, rk, q, t, u, c, w, b, rare, rn, noise, head):
    # Use a fine-grained target-density calibration instead of relying on panel size alone.
    a = {k: v[:, j] for j, k in enumerate(names)}
    off = layout(q)[0]
    # Relative scores must use the actual inference candidate set.
    for k in ("W", "C", "M", "B", "P23"):
        s = a[k + "_peak"]
        a[k + "_deficit"] = s - np.maximum.reduceat(s, off)[q]
    for k in ["peak", "diffuse", "exclusive"]:
        a["votes_" + k] = sum(
            ((s > 0) & (s == np.maximum.reduceat(s, off)[q])).astype("f")
            for s in (a[j + "_" + k] for j in ("W", "B", "C", "P23"))
        )
    a.update(mcolumns(mol, rk, off, q))
    a.update(dense(u, t, c))
    a.update({"graph_" + k: g[:, i] for i, k in enumerate(gn)})
    a.update(wg(w, b, t))
    a.update({"compete_" + k: rare[:, i] for i, k in enumerate(rn)})
    a["nomination"] = head.astype("f")
    # Dispersion is available on the original proposals and the neural-only complement.
    a["uncertain"] = np.nan_to_num(noise, nan=-1.0).astype("f")
    a["CPdelta"] = a["ligand_mass32"] - a["ligand_mass16"]
    a["CPenrichment"] = a["CPdelta"] - a["ligand_weak32"] + a["ligand_weak16"]
    for key, w0, cp in [
        ("levels", "wideg_agg32", "ligand_mass32"),
        ("temper", "wideg_delta", "CPdelta"),
        ("pharm", "wideg_pref32", "ligand_conditional32"),
    ]:
        a["sensor_" + key] = a[cp] - a[w0]
    a["view_W"] = a["wideg_Apeak"] - a["W_peak"]
    a["view_CP"] = a["ligand_peak"] - np.maximum(a["C_peak"], a["P23_peak"])
    a["phase_shift"] = a["ligand_peak"] - a["wideg_Apeak"]
    a["compete_margin"] = a["CPdelta"] - 0.35 * a["wideg_delta"]
    a["lag_mismatch"] = np.log(a[BO]) - np.log(a["m_rank"].clip(1))
    a["rankchange"] = a["prior_odds"] * (a["wideg_Apeak"] - a["ligand_peak"])
    a["weakprior"] = np.log1p(c[[1, 3]].sum(0)[t])
    a["assayprior"] = np.log1p(c.sum(0)[t])
    a["excess_weak"] = a["weakprior"] - a["assayprior"]
    for name in (
        "wideg_Apeak",
        "wideg_delta",
        "wideg_agg32",
        "ligand_peak",
        "ligand_mass32",
        "CPdelta",
        "wideg_diff",
        "ligand_d_vote",
        "compete_chem",
        "graph_pharm",
    ):
        val = a[name]
        a["contrast_" + name] = val - np.maximum.reduceat(val, off)[q]
    Z = np.stack([u.astype("f", copy=False) for u in a.values()], axis=1)
    assert np.isfinite(Z).all()
    return Z, list(a)


def mrg(first, second, ok):
    out = np.empty((len(ok),) + first.shape[1:], first.dtype)
    out[ok] = first
    out[~ok] = second
    return out


def chunks(lab):
    q, t, h = [lab[k] for k in ["q", "t", "head"]]
    gp = read(K / "arbitrary_graph.npz")
    m = read(K / "mol.npz")
    u = read(XROOT / "dev_graph.npz", ["x", "count"])
    w = read(XROOT / "dev_w_graph.npz", ["x", "count"])
    a = np.load(XROOT / "dev_extra_graph.npy", mmap_mode="r")
    b = np.load(XROOT / "dev_extra_w_graph.npy", mmap_mode="r")
    dests = json.loads((PVIEW / "index.json").read_text())
    offset = np.r_[layout(q)[0], len(q)]
    nex = 0
    for tag, group, tz, lo, hi in [
        ("23", "23", 0, 0, 18324),
        ("dev", "public_dev", 1, 18324, 21856),
    ]:
        ex = read(EX / f"extra{tag}.npz")
        rz = read(EX / f"rare{tag}.npz")
        met = Molecular("fusion01", group)
        assert np.array_equal(gp["names"], ex["gnames"])
        count = len(ex["rank"])
        zz = 0
        for j in range(lo, hi, 2048):
            k = min(hi, j + 2048)
            base = read(PVIEW / dests.pop(0))
            assert np.array_equal(base["names"], ex["names"])
            sl = slice(offset[j], offset[k])
            ok = h[sl] <= 5
            f = slice(int(base["lo"]), int(base["hi"]))
            n = (~ok).sum()
            e = slice(zz, zz + n)
            ae = slice(nex + zz, nex + zz + n)
            jj = rz["ix"] + offset[lo]
            idx = slice(*np.searchsorted(jj, [sl.start, sl.stop]))
            rare = np.zeros((len(ok), len(rz["names"])), "f")
            rare[jj[idx] - sl.start] = rz["x"][idx]
            noise = met.spread(q[sl] - lo, t[sl])
            x, names = combine_rows(
                mrg(base["x"], ex["x"][e], ok),
                base["names"].tolist(),
                mrg(gp["x"][f], ex["g"][e], ok),
                gp["names"].tolist(),
                mrg(m["value"][f], ex["value"][e], ok),
                mrg(m["rank"][f], ex["rank"][e], ok),
                q[sl] - j,
                t[sl],
                mrg(u["x"][f], a[ae], ok),
                u["count"],
                mrg(w["x"][f], b[ae], ok),
                w["count"][tz],
                rare,
                rz["names"].tolist(),
                noise,
                h[sl],
            )
            if zz == 0:
                print(tag, "features", x.shape)
            zz += n
            yield sl, x, names
        assert zz == count
        nex += count
        del met, ex, rz
    assert nex == len(b)
