"""Portable CPU inference over the three frozen response heads.

No training module, target measurement tables, GPU or PyTorch installation is
required to open this export. Raw scores are internal and never affinity estimates.
"""

from pathlib import Path
import numpy as np
from scipy.special import expit
from scipy import sparse
from threadpoolctl import threadpool_limits
import hashlib, json

T = 2637


def check(p, digest):
    with Path(p).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError("Inference file changed: " + Path(p).name)


def dense(x, w, n):
    return x @ w[n + ".weight"].T + w[n + ".bias"]


def ln(x, w, n):
    z = x - x.mean(-1, keepdims=True)
    return (z / np.sqrt((z * z).mean(-1, keepdims=True) + 1.0e-5)) * w[n + ".weight"] + w[n + ".bias"]


def bn(x, w, n):
    return (x - w[n + ".running_mean"]) / np.sqrt(w[n + ".running_var"] + 1.0e-5) * w[n + ".weight"] + w[
        n + ".bias"
    ]


def swish(x):
    return x * expit(x)


def cat(*a):
    return np.concatenate(a, axis=-1)


def short(x, w, name, i=0):
    return dense(swish(dense(x, w, name + "." + str(i))), w, name + "." + str(i + 2))


def unit(x, w, name):
    return x + 0.4 * dense(swish(dense(ln(x, w, name + ".l.0"), w, name + ".l.1")), w, name + ".l.4")


def molecule(x, w, s):
    z = swish(bn(dense(x, w, s + ".1"), w, s + ".2"))
    return ln(unit(dense(z, w, s + ".5"), w, s + ".6"), w, s + ".7")


def cross(x, p, w, px, d, a, M, affinity):
    n = len(x)
    c = d["direct"].shape[2]
    pc = p.sum(1, keepdims=True)
    wc = w.sum(1, keepdims=True)
    if affinity:
        p = p * (1.0 + 0.15 * (px - 6.0)).clip(0.65, 1.5)
        w = w * (1.0 - 0.12 * (px - 6.0)).clip(0.7, 1.5)
    p = p / np.sqrt(np.maximum(1.0, pc))
    w = w / np.sqrt(np.maximum(1.0, wc))
    counts = cat(np.log1p(pc), np.log1p(wc)) * 0.25
    mol = molecule(x, d, "mol")
    z = cat(p @ d["visible_pos"], w @ d["visible_neg"], counts)
    z = swish(dense(ln(z, d, "memory.0"), d, "memory.1"))
    prof = ln(unit(dense(z, d, "memory.4"), d, "memory.5"), d, "memory.6")
    gate = expit(short(cat(mol, prof, counts), d, "gate"))
    u = cat(mol, prof, mol * prof)
    u = swish(dense(ln(u, d, "shared.0"), d, "shared.1"))
    u = ln(dense(u, d, "shared.4"), d, "shared.5")
    fused = mol * gate[:, :1] + prof * ((pc > 0) * gate[:, 1:2]) + u * ((pc > 0) * gate[:, 2:])
    hist = d["history"]
    z = fused @ d["visible_target"].T + 0.50 * (mol @ d["private"].T) + hist[0]
    r = (fused + 0.25 * mol) @ d["aux"].T + hist[1]
    xy = (np.concatenate([p, w], axis=0) @ M).reshape(2, n, c, T).transpose(0, 1, 3, 2)
    z += (xy[0] * d["direct"][0, 0]).sum(2) - (xy[1] * d["direct"][0, 1]).sum(2)
    r += (xy[0] * d["direct"][1, 0]).sum(2) - (xy[1] * d["direct"][1, 1]).sum(2)
    features = cat(xy[0], xy[1], np.broadcast_to(a, (n, T, 3)), np.broadcast_to(counts[:, None], (n, T, 2)))
    other = short(features.reshape(-1, features.shape[-1]), d, "resp").reshape(n, T, 2)
    return np.stack([z + other[:, :, 0], r + other[:, :, 1]])


def residual(fp, p, w, px, d, M):
    n = len(fp)
    c = d["weight"].shape[1]
    m = molecule(fp, d, "encoder")
    x, e, b = ((m @ d["base"].T).reshape(n, 3, T) + d["response_prior"][None]).transpose(1, 0, 2)
    strength = np.where((px != 6) & (px > 0), (px.clip(2, 11) - 6.0).clip(-3.0, 4.0), p - 0.8 * w)
    delta = (strength - b).clip(-3.0, 3.0)
    pc = p.sum(1, keepdims=True)
    wc = w.sum(1, keepdims=True)
    u = p * (1.0 + 0.20 * strength).clip(0.55, 1.65) / np.sqrt(np.maximum(pc, 1.0))
    v = w * (1.0 - 0.20 * strength).clip(0.6, 1.65) / np.sqrt(np.maximum(wc, 1.0))
    err = delta * (p + w) / np.sqrt(np.maximum(pc + wc, 1.0))
    vec = np.stack([u, v, err])
    signal = (vec @ d["bank"]).transpose(1, 0, 2).reshape(n, -1)
    counts = cat(np.log1p(pc), np.log1p(wc)) * 0.4
    z = swish(dense(ln(cat(signal, counts), d, "profile.0"), d, "profile.1"))
    prof = ln(dense(z, d, "profile.4"), d, "profile.5")
    gate = expit(short(cat(prof, m, counts), d, "gates")) * ((pc + wc) > 0)
    fused = ln(unit(swish(dense(cat(prof, m, prof * m, counts), d, "fuse.0")), d, "fuse.3"), d, "fuse.4")
    latent = (
        ((gate[:, :1] * fused + gate[:, 1:2] * prof) @ d["output"].T).reshape(n, 3, T).transpose(1, 0, 2)
    )
    msg = (vec.reshape(-1, T) @ M).reshape(3, n, c, T)
    a, v, r = (msg * d["weight"][:, None]).sum(2)
    basic = a - 0.8 * v
    rank = gate[:, 2:3] * basic + 0.35 * r
    resp = gate[:, 3:4] * (0.75 * basic + r)
    lift, sign, amp = latent + np.stack([rank, resp, 0.6 * resp])
    response = e + sign + d["link"][0] * (b + amp)
    combined = x + lift - d["link"][1].clip(0.0, 2.0) * np.logaddexp(0.0, -response)
    return np.stack([combined, response])


def predict(folder, fp, pos, neg, px, *, expected=None, bs=16, verify=True):
    folder = Path(folder)
    if expected:
        check(folder / "receipt.json", expected)
    info = json.loads((folder / "receipt.json").read_bytes())
    if info["format"] != 1:
        raise ValueError("Unsupported head file")
    if verify:
        for k, h in info["files"].items():
            check(folder / k, h)
    assert fp.shape[1:] == (4, 256) and fp.dtype == np.uint8
    assert pos.shape == neg.shape == px.shape == (len(fp), T) and not np.any((pos > 0) & (neg > 0))
    assert np.isin(pos, [0, 1]).all() and np.isin(neg, [0, 1]).all() and np.isfinite(px).all()
    x = np.unpackbits(fp, axis=-1).reshape(len(fp), 8192).astype("f")
    p, w, px = (np.asarray(a, dtype="f") for a in [pos, neg, px])
    with threadpool_limits(1, user_api="blas"):
        M = sparse.load_npz(folder / "messages.npz")
        votes = []
        for name in info["weights"]:
            with np.load(folder / name, allow_pickle=False) as f:
                d = {k: f[k] for k in f.files}
            rows = []
            for offset in range(0, len(fp), bs):
                j = slice(offset, offset + bs)
                if info["name"] == "px":
                    v = residual(x[j], p[j], w[j], px[j], d, M)
                else:
                    v = cross(x[j], p[j], w[j], px[j], d, d["attributes"], M, info["affinity"])
                rows.append(v)
            votes.append(np.concatenate(rows, axis=1))
            del d
        raw = np.stack(votes)
        assert np.isfinite(raw).all()
        pred = raw.astype("f2").astype("f").mean(0).astype("f2").astype("f")
    return pred, raw.mean(0)
