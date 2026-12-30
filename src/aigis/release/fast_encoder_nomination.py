"""Resident NumPy 1.26.4 sparse nomination, including its exact partition ties.

The parent runs the molecular networks under NumPy 2.4.6. The original helper
started a new process per ligand and reconstructed four protein transforms and
the target-conditional ligand scans on each invocation. Here only immutable
transforms and counts survive requests. The parent supplies fresh per-target
maxima from the same five-view scan that selected its ligand neighbours.
"""
from __future__ import annotations

from io import BytesIO
import os
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np

from .fast_encoder_search import SOURCES, TARGETS, nomination_inputs, supports


_MAX_BYTES = 8 << 20


def _write(stream, **arrays):
    with BytesIO() as packet:
        np.savez(packet, **arrays)
        length = packet.tell()
        if length > _MAX_BYTES:
            raise ValueError("Oversized nomination packet.")
        stream.write(struct.pack("<I", length))
        stream.write(packet.getbuffer())
        stream.flush()


def _read(stream):
    head = stream.read(4)
    if not head:
        return None
    if len(head) != 4:
        raise EOFError("Interrupted nomination header.")
    size, = struct.unpack("<I", head)
    if not 0 < size <= _MAX_BYTES:
        raise ValueError("Invalid nomination packet.")
    data = stream.read(size)
    if len(data) != size:
        raise EOFError("Interrupted nomination packet.")
    with np.load(BytesIO(data), allow_pickle=False) as packet:
        return dict(packet)


class Nominations:
    """Private, synchronous, strictly framed child. No input or scores on disk."""

    def __init__(self, config):
        env = os.environ.copy()
        env.pop("AIGIS_STAGING_TOKEN", None)
        env.update(
            AIGIS_ROOT=config.assets, AIGIS_NATIVE=config.native,
            PYTHONPATH=config.source, PYTHONNOUSERSITE="1",
        )
        self.ready = False
        self.child = subprocess.Popen(
            [config.nomination_python, "-B", "-P", "-m", __name__], env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

    def configure(self, banks):
        if self.ready:
            return
        _write(self.child.stdin, support=supports(banks))
        hello = _read(self.child.stdout)
        if hello is None or hello["version"].item() != "1.26.4":
            raise RuntimeError("Nomination requires the installed NumPy 1.26.4 helper.")
        self.ready = True

    def propose(self, five, m, mol, *, groups):
        _write(self.child.stdin, five=five, novel=mol.novel, groups=groups, **m)
        z = _read(self.child.stdout)
        if z is None:
            raise RuntimeError("Molecular nomination failed. No alternate nominations were used.")
        sparse = {k[3:]: v for k, v in z.items() if k.startswith("sp_")}
        return z["q"], z["t"], z["h"], sparse, z["rare"], z["names"].tolist(), z["bio"]

    def top14(self, mass):
        _write(self.child.stdin, mass=mass)
        out = _read(self.child.stdout)
        if out is None:
            raise RuntimeError("Molecular tie resolution failed.")
        return out["indices"]

    def close(self):
        if self.child is None:
            return
        child, self.child = self.child, None
        try:
            child.stdin.close()
        except BrokenPipeError:
            pass
        child.stdout.close()
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


class _Models:
    def __init__(self, root):
        from aigis.phase15 import biology
        self.shared = biology.shared_axis(root)
        self.sparse = biology.sparse_axis(root)
        self.gate = biology.GatedTransfer(root)
        self.graph = biology.GraphNominator(root)
        self.calibration = biology.SparseCalibration(root)
        self.nominator = biology.SparseNominator(self.graph, self.sparse)

    def predict(self, support, five, novel, groups, **m):
        from aigis.phase15._stack import coords15, extension15

        if (groups.shape != (len(SOURCES), 2 * TARGETS, 3) or groups.dtype != np.float32
                or five.shape != (1, 5, 256) or five.dtype != np.uint8):
            raise ValueError("Wrong molecular nomination layout.")
        wide, raw = nomination_inputs(groups, support, self.shared, self.sparse)
        q, t, h = coords15.propose(self.graph, self.nominator, m, novel, raw)
        if len(np.unique(q.astype("i8") * TARGETS + t)) != len(t):
            raise ValueError("Duplicate protein proposals.")
        sparse = coords15.sparsefeat(raw, q, t)
        names, rare = extension15.rare_design(self.nominator, raw, q, t)
        b = self.calibration.predict(raw, five, q, t)
        return dict(
            q=q, t=t, h=h,
            rare=np.column_stack([rare, *b.values()]).astype("f", copy=False),
            names=np.array(names + list(b)), bio=self.gate.project(q, t, *wide),
            **{"sp_" + k: a for k, a in sparse.items()},
        )


def _serve():
    if np.__version__ != "1.26.4" or not __debug__:
        raise RuntimeError("Use the chemistry interpreter for nomination.")
    models = _Models(Path(os.environ["AIGIS_ROOT"]).resolve(strict=True))
    first = _read(sys.stdin.buffer)
    if first is None:
        return
    support = first["support"]
    if support.shape != (len(SOURCES), 2, TARGETS) or support.dtype != np.int32:
        raise ValueError("Wrong molecular support layout.")
    _write(sys.stdout.buffer, version=np.array(np.__version__))
    while True:
        request = _read(sys.stdin.buffer)
        if request is None:
            break
        if set(request) == {"mass"}:
            from aigis.phase15.witness import top14
            _write(sys.stdout.buffer, indices=top14(request["mass"]))
        else:
            _write(sys.stdout.buffer, **models.predict(support, **request))
        del request


if __name__ == "__main__":
    _serve()
