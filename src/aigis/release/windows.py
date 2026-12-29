"""Windows loader for the exact integer-intersection projection used on Linux."""
import ctypes as ct
import os
from pathlib import Path
import subprocess
import tempfile

from research.phase20 import candidate

from .installation import file_sha


def projection(source, expected):
    if os.name != "nt" or ct.sizeof(ct.c_void_p) != 8 or file_sha(source) != expected:
        raise ValueError("Use 64-bit Windows and the registered chemical matrix source.")
    directory = Path(tempfile.mkdtemp(prefix="projection-", dir=os.environ["TMPDIR"]))
    binary = directory / "projection.dll"
    subprocess.run(["g++", "-std=c++17", "-fopenmp", "-O3", "-fno-fast-math",
                    "-ffp-contract=off", "-march=native", "-shared", str(source), "-o", str(binary)],
                   check=True, cwd=directory, stdin=subprocess.DEVNULL)
    library = ct.CDLL(str(binary))
    d, i = ct.c_void_p, ct.c_int
    library.affinity.argtypes = i, i, d, d, d, d, d, i
    library.sizes.argtypes = i, d, d, i
    library.affinity.restype = library.sizes.restype = None
    return library


def calibrator(root, threads):
    """Bind the Windows DLL for one constructor inside the isolated model process."""
    info = candidate.kernel_index()
    sources = {name: key for name, key in info["source_lf"].items()
               if name.endswith(".py") and name != "chemistry_clear20.py"}
    native = candidate.ROOT / "native"
    api = candidate.local_sources(native, sources, "chemical_live20")
    path = native / "chemical_matrix20.cpp"
    method = api.method
    original = method.compile_kernel
    try:
        method.compile_kernel = lambda: projection(path, method.FILE)
        return api.Calibrator(*candidate.kernel_paths(root), candidate.KERNEL_MODEL,
                              threads=threads, role="mean")
    finally:
        method.compile_kernel = original
