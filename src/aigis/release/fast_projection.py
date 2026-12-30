"""Read frozen projection tables in place and sum their integer dot products.

Only the operator's verified files are mapped. No changes to the fitted tables
or the original dequantisation. This module is private to the ordering worker.
"""
from __future__ import annotations

import ctypes
from functools import lru_cache
from pathlib import Path
import shutil
import struct
import subprocess
from types import SimpleNamespace
from zipfile import ZIP_STORED, ZipFile

from .installation import file_sha
from .local_specialist import stamp

NATIVE = "c16b58d73d0dcdcf9f08266997eaa93077ac77da4b885aeb5268230532a6e9f7"


def compile_native(directory):
    source = Path(__file__).with_name("fast_order_dot.cpp")
    destination = Path(directory) / "project.dll"
    if file_sha(source) != NATIVE or destination.exists():
        raise ValueError("Expected original projection kernel and a new destination.")
    compiler = shutil.which("g++")
    if not compiler:
        raise ValueError("Projection requires a local C++17 compiler.")
    subprocess.run([compiler, "-std=c++17", "-O3", "-fopenmp", "-fno-fast-math",
                    "-ffp-contract=off", "-march=native", "-shared", str(source),
                    "-o", str(destination)], check=True, stdin=subprocess.DEVNULL)
    return destination


class Dot:
    def __init__(self, library, threads):
        import numpy as np

        self.threads = threads
        self.lib = ctypes.CDLL(str(library))
        self.run = self.lib.project
        self.run.argtypes = [ctypes.c_int] * 4 + [ctypes.c_void_p] * 3
        self.run.restype = ctypes.c_int
        rng = np.random.default_rng(5091)
        for n in (1, 2, 3, 6, 16):
            x = rng.integers(65536, size=(n, 317), dtype=np.uint16)
            q = rng.integers(-(1 << 22), (1 << 22) + 1, size=(23, 317), dtype=np.int32).T
            x[0] = 65535
            q[:, 0] = -(1 << 22)
            q[:, 1] = 1 << 22
            np.testing.assert_array_equal(self(x, q), x.astype("d") @ q.astype("d"))

    def __call__(self, x, q):
        import numpy as np

        if (x.ndim != 2 or q.ndim != 2 or q.shape[0] != x.shape[1]
                or x.dtype != np.uint16 or q.dtype != np.int32
                or not q.flags.f_contiguous):
            raise ValueError("Incompatible projection coefficient matrix.")
        x = np.require(x, requirements=["C", "A"])
        out = np.empty((len(x), q.shape[1]), "d")
        if self.run(*x.shape, q.shape[1], self.threads, x.ctypes.data, q.ctypes.data, out.ctypes.data):
            raise ArithmeticError("Invalid integer projection dimensions.")
        return out


def _members(path, keys, pin):
    """Map simple non-object NPY members of a content-checked stored archive."""
    import numpy as np

    result = {}
    with Path(path).open("rb") as stream, ZipFile(stream) as z:
        if len(z.infolist()) != len(set(z.namelist())):
            raise ValueError("Duplicate projection members.")
        for key in keys:
            name = key + ".npy"
            item = z.getinfo(name)
            if item.compress_type != ZIP_STORED or item.flag_bits & 1:
                raise ValueError("Expected a plain projection member.")
            stream.seek(item.header_offset)
            magic, size, extra = struct.unpack("<4s22xHH", stream.read(30))
            if magic != b"PK\x03\x04" or stream.read(size) != name.encode("ascii"):
                raise ValueError("Wrong projection member.")
            stream.seek(extra, 1)
            start = stream.tell()
            if np.lib.format.read_magic(stream) != (1, 0):
                raise ValueError("Expected NPY v1.")
            shape, f, dtype = np.lib.format.read_array_header_1_0(stream)
            offset = stream.tell()
            if (dtype.hasobject or dtype.kind not in "iuf"
                    or offset - start + dtype.itemsize * int(np.prod(shape)) != item.file_size):
                raise ValueError("Invalid projection dimensions.")
            result[key] = np.memmap(stream, dtype=dtype, mode="r", shape=shape,
                                    offset=offset, order="F" if f else "C")
    # The original .npz uses odd ZIP offsets. The integer kernel accepts
    # byte addresses using explicit unaligned loads. Generic native consumers
    # of the much smaller reference fields still receive aligned arrays.
    for key, a in result.items():
        if key != "q" and not a.flags.aligned:
            result[key] = np.require(a, requirements=["A"])
    pin()
    return result


def mapped(session, t, verified, *, library=None):
    import numpy as np

    app, live = session.service, session.live
    dot = Dot(library or compile_native(t.TMP), t.THREADS)
    root = t.ROOT.parent
    c = live.c

    def members(p, keys, digest):
        if verified is None:
            c.pin(p, digest)
            identity = stamp(p)
        else:
            meta = verified[p.relative_to(root).as_posix()]
            if digest != meta["sha256"]:
                raise ValueError("Projection source is outside the sealed installation.")
            identity = meta["stat"]

        def pin():
            if p.is_symlink() or stamp(p) != identity:
                raise ValueError("Projection source changed.")

        pin()
        return _members(p, keys, pin)

    @lru_cache(maxsize=4)
    def reference(k):
        meta = app.fold[str(k)]
        ref = members(app.root / f"omit{k}" / "reference.npz",
                      ("fp", "root", "eligible", "control", "protein"), meta["reference"])
        counts = app.root / "competition" / f"fold{k}" / "counts.npz"
        freq = c.read(c.pin(counts, meta["counts"]))["frequency"]
        c.eq(app.eligible, ref["eligible"])
        if freq.shape != (c.S, 5):
            raise ValueError("Invalid projection frequencies.")
        return SimpleNamespace(**ref, frequency=freq)

    @lru_cache(maxsize=12)
    def coefficients(k, j):
        group, field = live.issue.store.fit.COUNTS[j]
        if (group, field) != ("combined", j):
            raise ValueError("Unexpected projection role.")
        tag = group + "_" + live.solve.FIELDS[j]
        pin = app.fold[str(k)]["weights"][tag]
        table = members(app.root / f"omit{k}" / f"{tag}.npz", ("q", "shift"), pin)
        q, shift = table["q"], table["shift"]
        if (q.dtype != np.int32 or not q.flags.f_contiguous or shift.shape != (q.shape[1],)
                or q.shape[1] != len(app.eligible) or shift.dtype != np.int16
                or len(q) * live.solve.MAX * live.solve.COEFFICIENT >= 2**53
                or q.min() < -live.solve.COEFFICIENT or q.max() > live.solve.COEFFICIENT):
            raise ValueError("Invalid signed projection table or sum range.")
        return q, shift

    def project(matrix, k, j):
        q, shift = coefficients(k, j)
        block = dot(matrix, q)
        return (np.ldexp(block, -shift) / live.solve.MAX).astype("f")

    app._ref = reference
    session.coefficients = coefficients
    session.project_coefficients = project
