"""Full-capacity arbitration on the frozen candidate pool."""

from .base15 import K
from .boost15 import BOT
from .combine15 import sourcep
from .context15 import BHEADS
from .context15 import CON
from .context15 import DHEADS
from .context15 import baseline
from .decision15 import DEC
from .routes import input_data
from .space14 import read
from scipy.special import expit
from scipy.special import log_expit
import numpy as np

TAGSET = "front budget last debate screen panel".split()

BIOR = K.parent / "biological"


def load_dev():
    v = read(K / "combined_anchor.npz")
    ix = baseline(v)
    h = {k: read(BOT / k / "pred.npz")["score"] for k in BHEADS + ["complement"]}
    d = {k: read(DEC / "stacked" / k / "pred.npz")["score"] for k in DHEADS}
    z = {k: read(CON / k / "delta.npz")["delta"] for k in TAGSET}
    p = sourcep()
    bio = np.load(BIOR / "dev_offsets.npy", mmap_mode="r")
    assert bio.shape == (len(v["t"]), 4)
    m, y = input_data()
    return v, ix, h, d, z, p, bio, m, y


def arb(v, ix, H, D, M, p, B, m, net=None, raw=None):
    q, t = v["q"], v["t"]
    a = v["member"]
    b = v["order"]
    # Different cells receive different source mixtures even in a common test corpus.
    e, l, c = p[q].T
    f = e + 0.55 * l
    src = (c > 0.37).astype("f")
    distant = expit(
        (0.46 - np.maximum.reduce([m["dist" + k] for k in ["W", "C", "P23", "B"]]))
        * 16.0
    )[q]
    A = B[:, 0]
    R = B[:, 1]
    z = dict(
        base=a,
        order=b,
        coverage=a + A,
        priority=b + R,
        admit=a + 1.55 * A,
        tentative=a + 0.52 * A,
        anchor=a + 0.92 * (1.0 - c) * A,
        measured=a + 0.85 * A + 0.45 * log_expit(H["selectivity"]),
        evidence=a + 1.2 * f * A,
        general=a + 1.4 * distant * A,
        interest=a + 0.68 * B[:, 2],
        resist=a - 0.95 * B[:, 3],
        pair=a + 0.36 * (B[:, 2] - B[:, 3]),
    )
    z.update(
        {"H_" + k: w for k, w in H.items() if k not in ["selectivity", "observation"]}
    )
    z.update({"D_" + k: w for k, w in D.items() if k not in ["measured", "recorded"]})
    z.update(
        {
            "route": (e * D["first"] + l * D["weak"] + c * D["paper"]),
            "match": (e * D["best"] + l * D["front"] + c * D["first"]),
            "counter": D["recorded"] + log_expit(D["measured"]),
            "suppress": a + log_expit(D["measured"]),
            "response": b + 0.93 * log_expit(H["selectivity"]),
            "calm": b + 0.80 * log_expit(D["measured"]),
            "outcome": H["observation"] + log_expit(H["selectivity"]),
            "visible": b + 0.8 * (e + l) * log_expit(D["measured"]),
            "judicial": b + 0.57 * np.minimum(0.0, H["selectivity"]),
            "uplift": b
            + 0.47 * (1.0 - c) * (D["measured"] - H["selectivity"]).clip(-1.5, 1.5),
            "guard": a + 0.86 * np.minimum(0.0, H["selectivity"]),
            "skeptic": D["weak"] - 0.43 * np.abs(D["best"] - D["weak"]),
            "defer": a + np.where(src > 0, 0.5, 0.20) * (D["ramp"] - a),
            "credit": a + 0.45 * distant * (D["best"] - a).clip(-0.95, 1.4),
        }
    )

    def adj(base, ds, scale=1.0, stack=None):
        y = base.copy()
        y[ix] += ds * scale
        if stack is not None:
            y += stack
        return y

    zz = {k: np.clip(M[k], -3, 3) for k in M}
    z.update(
        dict(
            attack=adj(b, zz["front"]),
            stress=adj(a, zz["budget"]),
            cutoff=adj(a, zz["last"]),
            judge=adj(b, zz["debate"]),
            condition=adj(b, zz["screen"]),
            explore=adj(a, zz["panel"]),
            challenge=adj(b, zz["last"], 0.58),
            power=adj(b, zz["last"], 0.60, (1.0 - c) * R),
            breadth=adj(a, zz["last"], 1.05, A),
            cover=adj(a, zz["budget"], 1.1, A),
            contact=adj(a, zz["screen"], 0.82, A),
            resolve=adj(a, zz["panel"], 0.7, A),
        )
    )
    if net:
        for name, pred in net.items():
            key = "N_" + name + "_"
            x, y, z0, v0 = pred.transpose(2, 0, 1)
            z[key + "admit"] = adj(a, (x - a[ix]).clip(-3, 3))
            z[key + "lead"] = adj(b, (y - b[ix]).clip(-3, 3))
            z[key + "conditional"] = adj(b, log_expit(z0), 0.77)
            z[key + "anchored"] = adj(a, (x - a[ix]).clip(-2.4, 2.4), 0.94, A)
            z[key + "expected"] = adj(
                b, ((v0 + log_expit(z0)) - b[ix]).clip(-2.0, 2.0), 0.56
            )
    if raw:
        cp = raw["focus"]
        bp = raw["broad"]
        z0 = raw["response"]
        s0 = f * cp + (1.0 - f) * bp
        z.update(
            dict(
                molecule=raw["select"],
                mol_bias=s0,
                conditional=b + 0.69 * log_expit(z0),
                distant=b + 0.45 * distant * s0,
                confirmed=a + 0.60 * A + 0.19 * s0,
                agree=b + 0.22 * s0 + 0.25 * log_expit(z0),
            )
        )
    return {k: v.astype("f", copy=False) for k, v in z.items()}
