"""Optional exact CPU acceleration for a warm, established model installation.

Only immutable fitted assets are kept. The per-call scanner shares the census
and the carrier readout over a single chemical order, then discards all buffers.
The ridge calculation uses an unsigned-by-signed 16-bit product with a 64-bit
sum. All other operations reuse the checked placement and identity policies.
"""
from __future__ import annotations

import copy
import ctypes
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

from .installation import file_sha


_SOURCES = {
    "reduction.cpp": "7c1b7ce48d1fe61bcf5798ef582a6ec9810ae0a4c2595b3777cbf40def6e4d40",
    "scan.cpp": "19195b0c835963e84bf1db8e384f0404fa8e0555d912eb4ef29ece3161bbf034",
}
_UPSTREAM = {
    "dual20.cpp": "5d979d936dd045c5c6b240d27e5f7f34db5022b638aea92a30440d15e56764b6",
    "excess20.cpp": "9d5ca9f4fe75435d0b19d0915fb15f65c175cf1652ea9635dc1da239fec54aa8",
}
_BYTES = 2_399_780_100
_RUNTIME = Path(__file__).resolve().parent


def _check(path: Path, expected: str):
    if not path.is_file() or file_sha(path) != expected:
        raise ValueError(f"Missing or changed acceleration asset {path.name}.")
    return path


def supported() -> str:
    """Reject a mismatched host before starting a long-lived model worker."""
    if (sys.platform != "linux" or platform.machine().lower() not in ("x86_64", "amd64")
            or sys.byteorder != "little" or ctypes.sizeof(ctypes.c_void_p) != 8):
        raise RuntimeError("Accelerated inference requires Linux on x86-64.")
    info = Path("/proc/cpuinfo").read_text(encoding="ascii", errors="replace")
    flags = [set(line.partition(":")[2].split()) for line in info.splitlines()
             if line.partition(":")[0].strip() == "flags"]
    if not flags or not all({"avx2", "popcnt"} <= row for row in flags):
        raise RuntimeError("Accelerated inference requires AVX2 and POPCNT on every visible CPU.")
    compiler = shutil.which("g++")
    if not compiler:
        raise RuntimeError("Accelerated inference needs g++ with C++17 and OpenMP.")
    for name, digest in _SOURCES.items():
        _check(_RUNTIME / name, digest)
    return compiler


def _compile(name, include=None):
    compiler = supported()
    args = [compiler, "-std=c++17", "-fopenmp", "-O3", "-fno-fast-math", "-ffp-contract=off",
            "-march=native", "-fPIC", "-shared"]
    if include is not None:
        for filename, digest in _UPSTREAM.items():
            _check(include / filename, digest)
        args.extend(["-I", str(include)])
    with tempfile.TemporaryDirectory(prefix="aigis-cpu-") as tmp:
        output = Path(tmp) / "accelerated.so"
        try:
            subprocess.run([*args, str(_RUNTIME / name), "-o", str(output)], check=True,
                           cwd=tmp, stdin=subprocess.DEVNULL)
            return ctypes.CDLL(str(output))
        except (subprocess.CalledProcessError, OSError) as error:
            raise RuntimeError(f"Failed to compile or load {name}. Check g++, OpenMP and temporary storage.") from error


def _layout(a, dtype):
    return a.dtype == np.dtype(dtype) and a.flags.c_contiguous and a.flags.aligned


class _Reduction:
    def __init__(self, threads):
        self.lib = _compile("reduction.cpp")
        self.bits = self.lib.vector_bits()
        if self.bits not in (256, 512):
            raise RuntimeError("The compiler did not enable the requested vector instructions.")
        p, i = ctypes.c_void_p, ctypes.c_int
        self.lib.reduce_exact.restype = i
        self.lib.reduce_exact.argtypes = [i, i, i, p, p, p, p, i, i]
        self.threads = threads

    @staticmethod
    def offset(weights):
        # With -32768 excluded, two centered products always fit in int32.
        if (not _layout(weights, "i2") or weights.ndim != 2 or not 0 < len(weights) <= 100_000
                or not 0 < weights.shape[1] < 10_000 or weights.min() < -32_767):
            raise ValueError("Unsupported signed coefficient bank.")
        return weights.sum(1, dtype="i8") * 32768

    def execute(self, gram, weights, offset):
        if (not _layout(gram, "u2") or gram.ndim != 2 or not _layout(weights, "i2")
                or weights.ndim != 2 or weights.shape[1] != gram.shape[1]
                or not _layout(offset, "i8") or offset.shape != (len(weights),)
                or not 0 < len(gram) <= 512 or not 0 < len(weights) <= 100_000):
            raise ValueError("Misaligned ridge operands.")
        result = np.empty((len(gram), len(weights)), dtype="f8")
        status = self.lib.reduce_exact(*gram.shape, len(weights), gram.ctypes.data, weights.ctypes.data,
                                       offset.ctypes.data, result.ctypes.data, self.threads, 6)
        if status:
            raise ArithmeticError("Invalid ridge dimensions or CPU allocation.")
        return result

    def verify(self):
        rng = np.random.default_rng(292912)
        for m in (1, 15, 16, 17, 31, 32, 33, 271, 9161):
            x = rng.integers(0, 65536, (13, m), dtype="u2")
            y = rng.integers(-32_767, 32_768, (7, m), dtype="i2")
            x[0], x[1], x[2], x[3] = 65535, 0, 32768, 32767
            y[0], y[1], y[2] = 32767, -32767, 0
            x[4, ::2], x[4, 1::2] = 65535, 0
            y[3, ::2], y[3, 1::2] = -32767, 32767
            actual = self.execute(x, y, self.offset(y))
            expected = x.astype("i8") @ y.astype("i8").T
            if not np.array_equal(actual, expected):
                raise ArithmeticError("Molecular reduction failed its integer self-test.")


def preflight() -> dict:
    """Check the compiler and vector arithmetic without opening any fitted assets."""
    dot = _Reduction(1)
    dot.verify()
    return dict(vector_bits=dot.bits, retained_bank_bytes=_BYTES, kernels=_SOURCES.copy())


class _Resident:
    """Hold the verified kernel once and delegate each placement to the fitted model."""
    def __init__(self, model, dot):
        self.model = model
        self.dot = dot
        self.engine = model.engine
        self.threads = model.threads
        self.pairs = []
        total = 0
        for source, digest in model.files:
            with np.load(_check(Path(source), digest), allow_pickle=False) as data:
                fp, coefficients, prior, scale = (data[k] for k in ("fp", "coefficients", "moments", "scale"))
            if (fp.shape != (len(fp), 5, 256) or fp.dtype != np.uint8
                    or coefficients.shape != (2117, 5, 2, len(fp)) or not _layout(coefficients, "i2")
                    or prior.shape != (2117, 5, 2) or scale.shape != prior.shape
                    or not np.isfinite(prior).all() or not np.isfinite(scale).all()):
                raise ValueError("Unexpected fitted kernel dimensions or coefficients.")
            for a in (fp, coefficients, prior, scale):
                a.setflags(write=False)
                total += a.nbytes
            weights = coefficients.reshape(-1, len(fp))
            self.pairs.append((self.engine.pack(fp), weights, dot.offset(weights), scale, prior))
        if len(self.pairs) != 6 or total != _BYTES:
            raise ValueError("Unexpected molecular support bank.")

    def average(self, fp):
        packed = self.engine.pack(fp)
        total = summary = None
        for trained, weights, offset, scale, prior in self.pairs:
            gram = self.engine.matrix(packed, trained)
            value = self.dot.execute(gram, weights, offset).reshape(len(fp), 2117, 5, 2)
            value *= scale / 65535
            value += prior[:, :, 0, None]
            if not np.isfinite(value).all():
                raise ArithmeticError("Non-finite ridge output.")
            # Match the original per-fit rounding before averaging in the signed order.
            if total is None:
                total, summary = value.astype("f4"), prior.astype("f4")
            else:
                total += value.astype("f4")
                summary += prior.astype("f4")
        return total / np.float32(len(self.pairs)), summary / np.float32(len(self.pairs))

    def rank(self, fp, axis, head, names, posterior):
        from threadpoolctl import threadpool_limits
        fields = sys.modules["tail_score20"]
        if (not 0 < len(fp) <= 512 or len(fp) != len(posterior) or tuple(names) != fields.RAW
                or axis.shape != (fields.SIZE,) or not np.all(np.diff(axis) > 0)
                or axis.min() < 0 or axis.max() >= 2637 or not self.model.clear(fp).all()):
            raise ValueError("Invalid molecular inputs, target axis or identity clearance.")
        with threadpool_limits(self.threads, user_api="blas"):
            predicted, prior = self.average(fp)
        candidates, scores, orders = [], [], []
        with threadpool_limits(1, user_api="blas"), threadpool_limits(self.threads, user_api="openmp"):
            for lo in range(0, len(fp), fields.BATCH):
                ix = slice(lo, lo + fields.BATCH)
                x = fields.aligned({k: z[ix] for k, z in head.items()}, names, posterior[ix])
                ids, menus, values = self.model.block(predicted[ix], prior, x, axis)
                candidates.append(ids)
                scores.append(values["assigned"])
                orders.append(menus["assigned"])
        ids, logits, order = map(np.concatenate, (candidates, scores, orders))
        if not np.all(np.diff(np.sort(order, axis=1), axis=1) > 0):
            raise ValueError("Duplicate ranked target.")
        indices = sys.modules["error_scalar20"].coordinates("assigned")
        return SimpleNamespace(candidates=ids, axis=axis, logits={"assigned": logits},
                               offers={"assigned": ids[:, indices]}, orders={"assigned": order})


class _Census:
    """Compile against the exact same signed scanner, carrier and tie implementation."""
    def __init__(self, forecast):
        self.source = copy.copy(forecast)
        carrier = forecast.dual.carrier
        scanner = forecast.scanner.sc
        if not (scanner.obj is carrier.obj and scanner.z is carrier.z and scanner.cnt is carrier.cnt):
            raise ValueError("The two readers require identical backing arrays.")
        folder = Path(sys.modules[type(carrier).__module__].__file__).resolve().parent
        self.lib = _compile("scan.cpp", include=folder)
        self.lib.aigis_scan.restype = ctypes.c_int
        self.lib.aigis_scan.argtypes = [ctypes.c_int] * 5 + [ctypes.c_void_p] * 11
        self.count = m = len(carrier.z)
        d = carrier.obj
        if (not 1 <= m <= 3_000_000 or carrier.z.shape != (m, 5, 256) or carrier.cnt.shape != (m, 5)
                or d.ptr.shape != (m + 1,) or d.ptr[0] != 0 or not np.all(np.diff(d.ptr) >= 0)
                or d.target.shape != d.code.shape or d.target.shape != (int(d.ptr[-1]),)
                or d.support.shape != (12, 2117) or d.decoy.shape != (m,)
                or not len(d.target) or d.target.min() < 0 or d.target.max() >= 2117
                or d.decoy.min() < 0 or d.decoy.max() >= m or d.code.max() >= 2048):
            raise ValueError("Unexpected historical scanner dimensions or indices.")
        terms = [(carrier.z, "u1"), (carrier.cnt, "i2"), (d.ptr, "i4"), (d.target, "i2"),
                 (d.code, "u2"), (d.decoy, "i4"), (d.support, "i4")]
        if not all(_layout(array, dtype) for array, dtype in terms):
            raise ValueError("Unaligned historical evidence.")
        self.arrays = tuple(a for a, _ in terms)

    def compute(self, fp, threads, *, sample=False):
        n = len(fp)
        if fp.dtype != np.uint8 or fp.shape != (n, 5, 256) or not 1 <= n <= 48 or not 1 <= threads <= 8:
            raise ValueError("Wrong chemistry dimensions or CPU budget.")
        x = np.require(fp, requirements=["C", "A"])
        summary = np.empty((n, 12, 2117, 11), "f4")
        local = np.empty((n, 2117, 3, 15), "f4")
        witness = np.empty((n, 2117, 12), "i4") if sample else None
        values = (x, *self.arrays, summary, local)
        status = self.lib.aigis_scan(self.count, n, 2117, threads, 192, *(v.ctypes.data for v in values),
                                     witness.ctypes.data if sample else None)
        if status or not np.isfinite(summary).all() or not np.isfinite(local).all():
            raise ArithmeticError(f"Historical evidence scan failed ({status}).")
        return summary, local, witness

    def verify(self):
        # No user input, network or outcome. Include an all-tied query.
        fp = np.zeros((1, 5, 256), dtype=np.uint8)
        threads = self.source.threads
        ref = self.source.scanner.sc.predict(fp, threads)
        local, witness = self.source.dual.carrier.project(fp, threads, sample=True)
        a, b, w = self.compute(fp, threads, sample=True)
        for value, expected in ((a, ref), (b, local), (w, witness)):
            if not np.array_equal(value.view("u4"), expected.view("u4")):
                raise ArithmeticError("Shared historical census failed the reference self-test.")

    def offer(self, *args, **kwargs):
        # Make the buffer lifetime local to one invocation, including failures.
        view = copy.copy(self.source)
        view.scanner = copy.copy(view.scanner)
        view.scanner.sc = copy.copy(view.scanner.sc)
        view.dual = copy.copy(view.dual)
        transaction = _Readout(self)
        view.scanner.sc.predict = transaction.consume
        view.dual.carrier = transaction
        values = view.offer(*args, **kwargs)
        if transaction.pending is not None:
            raise RuntimeError("Unpaired historical molecular evidence.")
        return values


class _Readout:
    def __init__(self, census):
        self.census = census
        self.pending = None

    def project(self, fp, threads):
        if self.pending is not None:
            raise RuntimeError("Overlapping molecular batches.")
        summary, local, _ = self.census.compute(fp, threads)
        self.pending = (fp.copy(), threads, summary)
        return local

    def consume(self, fp, threads):
        if self.pending is None:
            raise RuntimeError("Missing carrier response.")
        original, budget, summary = self.pending
        self.pending = None
        if budget != threads or not np.array_equal(original, fp):
            raise ValueError("Unmatched molecular evidence.")
        return summary


def enable(models):
    """Enable only this isolated worker. Any failure aborts before the first request."""
    if (models.installation.response or models.installation.reviewed
            or models.installation.established not in ("kernel", "agreement", "average")):
        raise ValueError("Acceleration requires a warm established CPU-only installation.")
    dot = _Reduction(models.threads)
    dot.verify()
    census = _Census(models.molecule)
    census.verify()
    resident = _Resident(models.primary, dot)
    models.primary = resident
    models.molecule.offer = census.offer
