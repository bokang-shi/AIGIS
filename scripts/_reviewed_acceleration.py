"""Private optional accelerated child for reviewed_batch.py.

All substitutions are confined to a fresh, single-purpose process. The owner
of this installation must supply the exact original models and interpreters.
"""
from __future__ import annotations

from contextlib import contextmanager
import ctypes as ct
import hashlib
import importlib.util
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import types

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PROGRAM = "be494b244167c6f78b6e13968de3930d91c8c76409575d80221196c07bd9d423"
KERNEL = "01c5280c1e718b7dc940bf03cea6abbdbb86e1f13895ccac7e92596faa2c1b66"
PINS = {
    "field_raw18.py": "d301f01cbbae78da3a3891e1030fae2e36500f4d234a65897cbbff0f11df0ecd",
    "proteome_service18.py": "202ee3147757b058ceeb118007317ca91c57235c30614ffd39968d54a83f83a4",
    "horizon_net18.py": "67804b9a6852a178c12177b49875fdf009ccfa11094d54e9ae859468ceed19b9",
    "response_api18.py": "1987a5734ff60dba6d4039398c7bc8f425b65dd72043070a11201001fe7b2e0c",
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def verify_source(path, expected):
    content = path.read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(content).hexdigest() == expected, "Unexpected source for " + path.name)


def checked_worker():
    source = HERE / "_reviewed_worker.py"
    verify_source(source, PROGRAM)
    spec = importlib.util.spec_from_file_location("reviewed_worker", source)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    return worker


def compile_kernel():
    """Compile once inside the private allocation. Load no operator-supplied binaries."""
    require(sys.platform == "linux" and platform.machine() == "x86_64", "Use 64-bit x86 Linux.")
    require(str(torch.__version__).split("+")[0] == "2.9.1" and np.__version__ == "2.4.6",
            "Use the tested auxiliary environment with Torch 2.9.1 and NumPy 2.4.6.")
    cpu = Path("/proc/cpuinfo").read_text().splitlines()
    flags = [set(line.split(":", 1)[1].split()) for line in cpu if line.startswith("flags")]
    require(flags and all({"popcnt", "avx2", "f16c"} <= row for row in flags),
            "Require POPCNT, AVX2 and F16C on every processor.")
    model = next(line.split(":", 1)[1].strip() for line in cpu if line.startswith("model name"))
    compiler = shutil.which("g++")
    require(compiler is not None, "Load a GCC module with C++17 and OpenMP support.")
    version = subprocess.check_output([compiler, "-dumpfullversion"], text=True).strip()
    require(int(version.split(".")[0]) >= 11, "Use GCC 11 or later.")
    source = HERE / "_reviewed_acceleration.cpp"
    verify_source(source, KERNEL)
    binary = Path.cwd() / "reviewed.so"
    require(not binary.exists(), "Use an empty, private build directory.")
    options = ["-std=c++17", "-fopenmp", "-shared", "-fPIC", "-O3", "-mpopcnt", "-mavx2", "-mf16c",
               "-ffp-contract=off", "-fno-fast-math"]
    subprocess.run([compiler, *options, str(source), "-o", str(binary)], check=True)
    return ct.CDLL(str(binary)), dict(processor=model, compiler=version, torch=str(torch.__version__),
                                    numpy=np.__version__, kernel_sha256=KERNEL, options=options)


def domains():
    modules = {}
    for item in list(sys.modules.values()):
        path = getattr(item, "__file__", None)
        if not path or Path(path).name not in PINS:
            continue
        key = Path(path).name
        verify_source(Path(path), PINS[key])
        modules.setdefault(key, set()).add(item)
    require(set(modules) == set(PINS), "Incomplete reviewed implementation.")
    return modules


class GraphTorch:
    """Intercept just the fixed donor graph in the verified Horizon forward method."""
    def __init__(self, engine):
        self.engine = engine

    def __getattr__(self, name):
        return getattr(torch, name)

    def bmm(self, mass, edges):
        if edges.shape != (8, 1593, 18836):
            return torch.bmm(mass, edges)
        return self.engine.accumulate(mass, edges)


class Engine:
    def __init__(self, lib, threads):
        self.domains = domains()
        self.threads = threads
        require(1 <= threads <= 8, "Use one to eight CPU threads.")
        self.lib = lib
        lib.reviewed_counts.argtypes = [ct.c_int] * 3 + [ct.c_void_p] * 4
        lib.reviewed_counts.restype = ct.c_int
        lib.reviewed_graph.argtypes = [ct.c_int] * 2 + [ct.c_void_p] * 3
        lib.reviewed_graph.restype = ct.c_int
        self.aliases = []
        self.library = None
        self.checked = {}
        self.calls = {}

    def audit(self, name, result, oracle):
        """Compare the first call in each family against the installed reference."""
        self.calls[name] = self.calls.get(name, 0) + 1
        if name in self.checked:
            return
        original = oracle()
        if isinstance(result, torch.Tensor):
            result, original = result.cpu().numpy(), original.cpu().numpy()
        require(result.shape == original.shape and result.dtype == original.dtype
                and result.tobytes() == original.tobytes(), "Numerical mismatch in " + name)
        self.checked[name] = int(result.size)

    def similarities(self, queries, library, population=None):
        n, m = len(queries), len(library)
        require(1 <= n <= 16 and 1 <= m <= 1000000 and queries.dtype == library.dtype == np.uint8
                and queries.shape == (n, 5, 256) and library.shape == (m, 5, 256)
                and library.flags.c_contiguous, "Unexpected fingerprint array.")
        query = np.ascontiguousarray(queries)
        expected = None
        if population is not None:
            count = np.require(population, dtype=np.float32, requirements=["C", "A"])
            require(count.shape == (m, 5), "Mismatched reference population.")
            expected = count.ctypes.data
        output = np.empty((n, m, 5), dtype=np.float32)
        status = self.lib.reviewed_counts(n, m, self.threads, query.ctypes.data, library.ctypes.data,
                                          output.ctypes.data, expected)
        require(status == 0, "Inconsistent reference counts.")
        return output

    def jaccard(self, original, service, packed):
        require(str(service.dev) == "cpu" and len(service.fp) == service.n, "Unexpected field library.")
        tensor = torch.from_numpy(self.similarities(packed, service.fp).transpose(2, 0, 1).copy())
        self.audit("field", tensor, lambda: original(service, packed))
        return tensor

    def search(self, original, service, query):
        require(service.device == "cpu" and query.shape == (1, 5, 256), "Expected one CPU query.")
        sim = torch.from_numpy(self.similarities(query, service.fp, service.pop)[0])
        # Keep the precise Torch prefix and tie behaviour of the private installation.
        total = sim[:, 0].clone()
        for j in range(1, 5):
            total.add_(sim[:, j])
        value, idx = (total * .20).topk(192)
        values = sim[idx[:128]].numpy().astype(np.float16).astype(np.float32)
        near = .45 * values[:, 0] + .30 * values.max(1) + .25 * values.mean(1)
        result = dict(index=idx[:128].numpy()[None, :].astype(np.int32),
                      sim=value[:128].numpy()[None, :].astype(np.float16),
                      focus=near[None, :].astype(np.float16))
        reference = original(service, query) if "evidence_index" not in self.checked else {}
        for key, value in result.items():
            self.audit("evidence_" + key, value, lambda k=key: reference[k])
        return result

    def match(self, original, service, packed):
        reference = service.sources["earlier"]
        if not self.aliases:
            rows = service.catalog["earlier_all"]
            for col in range(5):
                view = np.ascontiguousarray(reference[rows, col]).view("V256").reshape(-1)
                self.aliases.append(np.unique(view))
            self.library = reference
        require(self.library is reference, "The reference library changed.")
        mask = np.zeros(len(packed), bool)
        for col, bank in enumerate(self.aliases):
            view = np.ascontiguousarray(packed[:, col]).view("V256").reshape(-1)
            pos = np.minimum(np.searchsorted(bank, view), len(bank) - 1)
            mask |= packed[:, col].any(1) & (view == bank[pos])
        self.audit("identity", mask, lambda: original(service, packed))
        return mask

    def accumulate(self, mass, edges):
        require(mass.device.type == edges.device.type == "cpu" and mass.dtype == edges.dtype == torch.float16
                and mass.ndim == 3 and mass.shape[0] == 8 and mass.shape[2] == 1593
                and 1 <= mass.shape[1] <= 16 and edges.shape == (8, 1593, 18836), "Unexpected graph.")
        a, b = mass.contiguous(), edges.contiguous()
        out = torch.empty((8, a.shape[1], 18836), dtype=torch.float16, device="cpu")
        status = self.lib.reviewed_graph(a.shape[1], self.threads, a.data_ptr(), b.data_ptr(), out.data_ptr())
        require(status == 0, "Unexpected number of nonzero weights in the reviewed graph.")
        self.audit(f"graph_{mass.shape[1]}", out, lambda: torch.bmm(mass, edges))
        return out

    @contextmanager
    def installed(self):
        replacements = {}

        def patch(cls, name, routine):
            key = (cls, name)
            if key in replacements:
                return
            original = getattr(cls, name)
            replacements[key] = original

            def call(instance, *args, **kwargs):
                return routine(original, instance, *args, **kwargs)

            setattr(cls, name, call)

        try:
            for module in self.domains["field_raw18.py"]:
                patch(module.LiveSurface, "jaccard", self.jaccard)
            for module in self.domains["proteome_service18.py"]:
                patch(module.Evidence, "search", self.search)
            for module in self.domains["response_api18.py"]:
                patch(module.Response, "aliases", self.match)
            for module in self.domains["horizon_net18.py"]:
                cls = module.Horizon
                if (cls, "forward") in replacements:
                    continue
                method = cls.forward
                replacements[cls, "forward"] = method
                namespace = dict(method.__globals__, torch=GraphTorch(self))
                alternative = types.FunctionType(method.__code__, namespace, method.__name__,
                                                 method.__defaults__, method.__closure__)
                alternative.__kwdefaults__ = method.__kwdefaults__
                cls.forward = alternative
            yield
        finally:
            for (cls, name), original in reversed(replacements.items()):
                setattr(cls, name, original)


def main():
    require(__debug__ and os.environ.get("PBS_JOBID") and Path.cwd() == Path(os.environ["TMPDIR"])
            and os.environ.get("CUDA_VISIBLE_DEVICES") == "-1", "Use the scheduled CPU launcher.")
    channel = os.dup(sys.stdout.fileno())
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    try:
        worker = checked_worker()
        lib, metadata = compile_kernel()
        plan = worker.checked_json(Path("plan.json").read_bytes())
        app = worker.build(plan["with_joint"], plan["response"])
        engine = Engine(lib, int(os.environ["THREADS"]))
        with engine.installed():
            for index, expected in enumerate(plan["requests"], 1):
                worker.issue(app, index, expected)
                os.write(channel, b"+")
        metadata.update(checked=engine.checked, calls=engine.calls,
                        alias_bytes=sum(array.nbytes for array in engine.aliases))
        worker.write_new(Path("acceleration.json"), worker.encode(metadata))
    finally:
        os.close(channel)


if __name__ == "__main__":
    main()
