"""Single-pass neighbour and signed target retrieval for the learned encoder.

Only rows of the *same* archived bank are shared between its two consumers.
The calibrated panel uses different ligands and a different similarity law.
"""
from __future__ import annotations

import ctypes
from contextlib import ExitStack, nullcontext
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np


_SOURCE = Path(__file__).with_suffix(".cpp")
DIGEST = "61f1c110799c2244d2a7543fbdae9b13c8449cfe2a463b0d805f1a09b022a8d8"
FLAGS = ("-std=c++17", "-O3", "-march=native", "-fno-fast-math", "-ffp-contract=off", "-shared")
SOURCES = ("W", "B", "C", "P23")
TARGETS = 2637


def compile_library(folder):
    compiler = shutil.which("g++")
    if not compiler or sys.byteorder != "little" or ctypes.sizeof(ctypes.c_void_p) != 8:
        raise RuntimeError("The learned scan requires a 64-bit little-endian host and g++.")
    raw = _SOURCE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Changed molecular search implementation. Reinstall the release.")
    source = Path(folder) / _SOURCE.name
    with source.open("xb") as stream:
        stream.write(raw)
    output = source.with_suffix(".dll" if os.name == "nt" else ".so")
    link = "-static" if os.name == "nt" else "-fPIC"
    subprocess.run(
        [compiler, *FLAGS, link, str(source), "-o", str(output)], check=True,
        cwd=folder, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    return output


def _layout(x, dtype, shape):
    return (x.dtype == np.dtype(dtype) and x.shape == shape
            and x.flags.c_contiguous and x.flags.aligned)


def _advise(matrix):
    """Hint the upcoming strided five-plane read without pinning host pages."""
    if os.name != "nt" or not isinstance(matrix, np.memmap) or not matrix.flags.c_contiguous:
        return False
    try:
        api = ctypes.WinDLL("kernel32.dll", winmode=0x800).PrefetchVirtualMemory
    except (OSError, AttributeError):
        return False
    # WIN32_MEMORY_RANGE_ENTRY is one pointer followed by a SIZE_T.
    region = (ctypes.c_size_t * 2)(matrix.ctypes.data, matrix.nbytes)
    return bool(api(ctypes.c_void_p(-1), ctypes.c_size_t(1), ctypes.byref(region), 0))


class Search:
    """A process-private library, with all buffers owned by the calling request."""

    def __init__(self, scratch=None):
        self.library = self.device = None
        self.retain = False
        self.stack = ExitStack()
        self.references = {}
        self.work = tempfile.TemporaryDirectory(prefix="aigis-search-", dir=scratch)
        try:
            path = compile_library(self.work.name)
            self.library = ctypes.CDLL(str(path))
            self.library.search_five.argtypes = [ctypes.c_int] * 4 + [ctypes.c_void_p] * 10
            self.library.search_five.restype = ctypes.c_int
            self.library.pack_graph.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 3
            self.library.pack_graph.restype = ctypes.c_int
            self.library.gather_graph.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 4
            self.library.gather_graph.restype = ctypes.c_int
        except BaseException:
            self.close()
            raise

    def close(self):
        self.release_references()
        if self.device is not None:
            self.device.close()
            self.device = None
        if self.library is not None and os.name == "nt":
            # No static pool or Python views into the kernel. On Windows the
            # private DLL must be unloaded before removing its scratch directory.
            from _ctypes import FreeLibrary
            FreeLibrary(self.library._handle)
        self.library = None
        self.work.cleanup()

    def release_references(self):
        self.references.clear()
        self.stack.close()

    def _reference(self, source, reference, keep):
        if not keep:
            return reference.opened()
        if source not in self.references:
            self.references[source] = reference, self.stack.enter_context(reference.opened())
        owner, values = self.references[source]
        if owner is not reference or owner.stat() != owner.identity:
            raise ValueError("Changed historical search mapping.")
        return nullcontext(values)

    def pack_graph(self, data):
        if not (1 <= len(data) <= 16384 and _layout(data, "f4", (len(data), 2048))):
            raise ValueError("Expected a full-precision graph tile.")
        layout = np.empty((len(data), 64, 2), dtype="i4")
        words = np.empty(data.size, dtype="i4")
        count = self.library.pack_graph(
            len(data), data.ctypes.data, layout.ctypes.data, words.ctypes.data,
        )
        if not 0 <= count <= data.size:
            raise ValueError("Graph packing failed.")
        return layout, words[:count]

    def gather_graph(self, words, starts, positions):
        n = len(starts)
        if (not 1 <= n <= 16384 or not _layout(starts, "i4", (n,))
                or not _layout(positions, "i8", (n + 1,))
                or not _layout(words, "i4", (len(words),)) or len(words) > 16384 * 2048
                or starts.min() < 0 or starts.max() > len(words)
                or positions[0] != 0 or positions.min() < 0 or positions.max() > len(words)):
            raise ValueError("Invalid donor tile or row selector.")
        counts = np.diff(positions)
        if counts.min() < 0 or counts.max() > 2048 or np.max(starts + counts) > len(words):
            raise ValueError("Invalid packed row extent.")
        result = np.empty(positions[-1], dtype="i4")
        if self.library.gather_graph(n, len(words), len(result), words.ctypes.data,
                                     starts.ctypes.data, positions.ctypes.data, result.ctypes.data):
            raise ValueError("Native packed row selection failed.")
        return result

    def scan(self, ref, five, bank, k, threads):
        """Return mean-Dice top-k, Morgan top-32, nearest direct Tanimoto and target evidence."""
        n, matrix, mass = ref
        width = ((n + 15) // 16) * 16
        q = len(five)
        ptr, signed = bank
        if not (
            1 <= q <= 160 and k in (128, 192) and k <= n <= 2_000_000
            and 1 <= threads <= 64 and _layout(five, "u1", (q, 5, 256))
            and _layout(matrix, "u8", (5, width // 16, 32, 16))
            and _layout(mass, "f4", (5, width))
            and _layout(ptr, "i4", (n + 1,)) and _layout(signed, "i2", (len(signed),))
            and 0 < len(signed) < 2**31 and ptr[0] == 0 and ptr[-1] == len(signed)
            and not np.any(ptr[1:] < ptr[:-1])
            and signed.min() >= -TARGETS and signed.max() < TARGETS
            and five[:, 0].any(axis=1).all()
        ):
            raise ValueError("Incompatible molecular search layout.")
        counts = np.unpackbits(five, axis=-1).sum(axis=-1, dtype=np.int32).astype("f4")
        if not _layout(counts, "f4", (q, 5)):
            raise ValueError("Invalid molecular view counts.")
        # Small libraries do less arithmetic than a full device upload costs.
        # Keep their native host path, including on the first cold request.
        if self.device is not None and q >= 64:
            result = self.device.scan(ref, five, bank, k, counts)
            if result is not None:
                return result
        idx = np.empty((q, k + 32), "i4")
        score = np.empty_like(idx, "f4")
        nearest = np.empty(q, "f4")
        groups = np.empty((q, 2 * TARGETS, 3), "f4")
        arrays = (five, matrix, counts, mass, ptr, signed, idx, score, nearest, groups)
        status = self.library.search_five(q, n, k, threads, *(a.ctypes.data for a in arrays))
        if status or idx.min() < 0 or idx.max() >= n or not np.isfinite(score).all():
            raise RuntimeError("Molecular scan failed.")
        return idx, score, nearest, groups

    def retrieve(self, search, banks, packed):
        hits, wide, groups = {}, None, {}
        keep = self.retain
        if keep:
            from emit20 import available
            # A warm view consumes file-backed, reclaimable pages only.
            # Avoid retaining all planes when the host is under pressure.
            keep = available() >= (4 if self.references else 7) * 2**30
        if not keep:
            self.release_references()
        for source in SOURCES:
            broad = source == "W"
            reference = search.reference if broad else search.refs[source]
            k = 192 if broad else 128
            with self._reference(source, reference, keep) as ref:
                _advise(ref[1])
                ix, sim, nearest, groups[source] = self.scan(
                    ref, packed, banks[source], k, search.threads,
                )
            # W retains the rounded Dice conversion. The general banks use
            # direct Tanimoto on the primary plane, as in history_encode20.
            converted = sim[:, k] / (2.0 - sim[:, k])
            if np.max(np.abs(converted - nearest)) > 2**-22:
                raise ArithmeticError("Inconsistent Morgan distance.")
            if broad:
                wide = dict(index=ix, sim=sim, nearest=converted)
            else:
                hits[source] = dict(index=ix[:, :k].copy(), sim=sim[:, :k].copy(), tanimoto=nearest)
        return hits, wide, groups


def supports(banks):
    """Count signed incidences *after* endpoint collapse, exactly as _panel."""
    def counts(source):
        signed = banks[source][1].astype(np.int32)
        group = np.where(signed < 0, TARGETS - signed - 1, signed)
        return np.bincount(group, minlength=2 * TARGETS).reshape(2, TARGETS).astype(np.int32)
    return np.stack([counts(source) for source in SOURCES])


def nomination_inputs(groups, support, shared, sparse):
    """Select the exact W and sparse target populations required by the frozen heads."""
    def select(i, axis):
        cells = groups[i]
        positive = cells[axis][None]
        weak = cells[axis + TARGETS, 0][None]
        return positive, weak, support[i][:, axis]

    full = select(0, shared)
    raw = {"t": sparse}
    for i, key in enumerate(SOURCES):
        positive, weak, count = select(i, sparse)
        raw[key] = positive
        raw[key + "_support"] = count[0]
        if key != "B":
            raw["-" + key] = weak[:, :, None]
            raw["-" + key + "_support"] = count[1]
    return full, raw
