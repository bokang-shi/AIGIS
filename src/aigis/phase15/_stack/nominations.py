"""Run the historical sparse nominee selection under its original NumPy build.

Argpartition makes no tie-order guarantee. NumPy 1.26 and 2.4 give different
protein IDs at a tied cutoff. Keep both computational paths in their original
versions and pass only numeric arrays over a local pipe.
"""

from io import BytesIO
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from .. import biology
from . import coords15, extension15
from ._location import _DATA, NATIVE


def build(five, m, novel):
    if np.__version__ != "1.26.4":
        raise RuntimeError(
            "Set AIGIS_NOMINATION_PYTHON to a Python environment with NumPy 1.26.4."
        )
    backend = biology.NativeScan(NATIVE("scan"))
    gate = biology.GatedTransfer(_DATA)
    graph = biology.GraphNominator(_DATA)
    cal = biology.SparseCalibration(_DATA)
    wide = gate.scan(five, native=backend)
    raw = biology.sparse_scan(_DATA, five, wide=wide, native=backend)
    nominator = biology.SparseNominator(graph, raw["t"])
    q, t, h = coords15.propose(graph, nominator, m, novel, raw)
    if len(np.unique(q.astype("i8") * 2637 + t)) != len(t):
        raise ValueError("Duplicate protein proposals")
    sparse = coords15.sparsefeat(raw, q, t)
    names, rare = extension15.rare_design(nominator, raw, q, t)
    b = cal.predict(raw, five, q, t)
    values = np.column_stack([rare, *b.values()]).astype("f", copy=False)
    return dict(
        q=q,
        t=t,
        h=h,
        rare=values,
        names=np.array(names + list(b)),
        bio=gate.project(q, t, *wide),
        **{"sp_" + k: a for k, a in sparse.items()},
    )


def _exchange(**arrays):
    python = Path(os.environ["AIGIS_NOMINATION_PYTHON"]).expanduser().absolute()
    if not python.is_file():
        raise FileNotFoundError(python)
    packet = BytesIO()
    np.savez(packet, **arrays)
    env = os.environ.copy()
    # Never import site packages from the GPU interpreter into the CPU process.
    src = Path(__file__).resolve().parents[3]
    if src.name == "src":
        env["PYTHONPATH"] = str(src)
    else:
        env.pop("PYTHONPATH", None)
    env["PYTHONNOUSERSITE"] = "1"
    result = subprocess.run(
        [str(python), "-B", "-m", __name__],
        input=packet.getvalue(),
        stdout=subprocess.PIPE,
        env=env,
        check=True,
    )
    with np.load(BytesIO(result.stdout), allow_pickle=False) as arrays:
        return dict(arrays)


def top14(mass):
    return _exchange(mass=mass)["indices"]


def process(five, m, novel):
    z = _exchange(five=five, novel=novel, **m)
    sparse = {k[3:]: v for k, v in z.items() if k.startswith("sp_")}
    return z["q"], z["t"], z["h"], sparse, z["rare"], z["names"].tolist(), z["bio"]


if __name__ == "__main__":
    with np.load(BytesIO(sys.stdin.buffer.read()), allow_pickle=False) as arrays:
        data = dict(arrays)
    if np.__version__ != "1.26.4":
        raise RuntimeError("Nomination requires NumPy 1.26.4")
    if "mass" in data:
        from ..witness import top14 as select

        output = {"indices": select(data["mass"])}
    else:
        five = data.pop("five")
        novel = data.pop("novel")
        output = build(five, data, novel)
    buf = BytesIO()
    np.savez(buf, **output)
    sys.stdout.buffer.write(buf.getvalue())
