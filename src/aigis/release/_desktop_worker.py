"""Local Windows entry point. Keep the original Reviewed runtime in its own interpreter."""
from __future__ import annotations

import hashlib
import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
from time import perf_counter


# One legacy Joint adapter declares only the Linux Broad identifier. The scorer
# includes the native search library digest, even when all model inputs match.
# Select the Windows identifier in this process and verify both full descriptors
# before accepting any query. Keep the original bundles, module and IDs on disk.
BROAD_WINDOWS = "d2d61ecce6563b67dd384d05ef1826640fd054a64cec9374419a429056a9b6ed"
BROAD_LINUX = "0125a0a3b857e454668bbb73b4bb49a74ed4172ee32f42a3c7152ced74d47615"
KERNEL_LINUX = "8730fbe0b14ba255d8bc6d6d845a72b773cf61a1176629f4f39f056eb2be6770"
KERNEL_WINDOWS = "a453fb9196f1395d10fd33a4a98a086e89f45da6ca43b18b248ab05973a56f04"
SUPPORT_SHA = "d47457752b032231340a5520e1c70c6b5fbbcec3d7a3f64654503995c53e959d"


def _validate_broad(config, scorer):
    def identifier(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()

    if (scorer != "AIGIS-18-Broad-" + BROAD_WINDOWS[:18]
            or config.get("kernel") != KERNEL_WINDOWS
            or identifier(config) != BROAD_WINDOWS
            or identifier(dict(config, kernel=KERNEL_LINUX)) != BROAD_LINUX):
        raise ValueError("The Windows and reference Broad configurations do not match.")


class _WindowsSupport:
    """Configure the trusted library when its upstream loader first requests it."""

    def __init__(self, root):
        self.path = root / "publication/bundles/series-514e2d250c12f783/evaluation/joint_supported18.py"

    def find_spec(self, fullname, path=None, target=None):
        if fullname != "joint_supported18":
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if (spec is None or Path(spec.origin).resolve() != self.path
                or hashlib.sha256(self.path.read_bytes()).hexdigest() != SUPPORT_SHA):
            raise ImportError("Unexpected Reviewed library source.")
        self._loader = spec.loader
        spec.loader = self
        return spec

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        self._loader.exec_module(module)
        if module.UPSTREAM != "AIGIS-18-Broad-" + BROAD_LINUX[:18]:
            raise ValueError("Unexpected reference Broad model.")
        module.UPSTREAM = "AIGIS-18-Broad-" + BROAD_WINDOWS[:18]


def _build(batch, paths):
    adapter = _WindowsSupport(Path(os.environ["XVIII"]).resolve(strict=True))
    sys.meta_path.insert(0, adapter)
    try:
        worker = batch.build(True, paths)
    finally:
        sys.meta_path.remove(adapter)
    model = worker.app.parent.service.direct.library.model
    _validate_broad(model.cfg, model.scorer)
    return worker


def main(program: Path, pin: str, *, optimized=False):
    scratch = Path.cwd().resolve()
    if (not __debug__ or sys.platform != "win32" or os.environ.get("PBS_JOBID")
            or scratch != Path(os.environ["TMPDIR"]).resolve()
            or os.environ.get("CUDA_VISIBLE_DEVICES") != "-1"
            or hashlib.sha256(program.read_bytes()).hexdigest() != pin):
        raise RuntimeError("Invalid local Reviewed environment or worker.")
    # Native libraries can write to stdout. Reserve a private descriptor for completions.
    channel = os.dup(sys.stdout.fileno())
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    try:
        # Keep Torch, NumPy and SciPy in the auxiliary environment. Add the chemistry
        # environment last for RDKit. It must not outrank the model's vendored code.
        chem = Path(os.environ["FIT_PY"]).resolve()
        site = chem.parent.parent / "Lib" / "site-packages"
        if site.is_dir():
            sys.path.append(str(site))
        spec = importlib.util.spec_from_file_location("_aigis_reviewed_batch", program)
        batch = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(batch)
        paths = batch.checked_json((scratch / "paths.json").read_bytes())
        worker = None
        for line in sys.stdin.buffer:
            if not re.fullmatch(rb"request-[a-z0-9_]+\n", line):
                raise ValueError("Invalid request directory name.")
            job = scratch / line.strip().decode("ascii")
            if job.resolve(strict=True) != job or not job.is_dir():
                raise ValueError("Expected a private request directory.")
            packet = batch.checked_json((job / "request.json").read_bytes())
            start = perf_counter()
            request = batch.Request.parse(packet, chemistry_python=None if optimized else str(chem))
            if (request.coverage != "reviewed" or not 1 <= request.size <= 512
                    or request.route not in ("balanced", "tail", "selective")
                    or request.response and not paths):
                raise ValueError("Unsupported local Reviewed request.")
            parsed = perf_counter()
            if worker is None:
                if optimized and (scratch / "operators.json").is_file():
                    operators = batch.checked_json((scratch / "operators.json").read_bytes())
                    path = Path(__file__).resolve().with_name("fast_reviewed_cache.py")
                    spec = importlib.util.spec_from_file_location("_aigis_reviewed_cache", path)
                    cache = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(cache)
                    if not isinstance(operators["sha256"], str):
                        raise ValueError("Require a Reviewed cache digest.")
                    worker = cache.build_worker(_build, batch, paths, Path(operators["directory"]),
                                                operators["sha256"])
                else:
                    worker = _build(batch, paths)
                if optimized:
                    # The private bundle owns its own 'aigis' import. Keep its
                    # search order unchanged and load only this sibling module.
                    path = Path(__file__).resolve().with_name("fast_reviewed.py")
                    spec = importlib.util.spec_from_file_location("_aigis_fast_reviewed", path)
                    module = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(module)
                    engine = module.ReviewedEngine(batch, worker)
            if optimized:
                built = perf_counter()
                forecast, _ = engine.compute(request)
                timings = dict(engine.timings, validation=parsed - start, models=built - parsed)
                batch.write_new(job / "timings.json", batch.encode(timings))
            else:
                forecast, _ = batch.compute(worker, request)
            batch.write_new(job / "forecast.json", forecast)
            os.write(channel, b"+")
    finally:
        os.close(channel)


if __name__ == "__main__":
    if sys.argv[3:] not in ([], ["--optimized"]):
        raise SystemExit("Unexpected local Reviewed option.")
    main(Path(sys.argv[1]), sys.argv[2], optimized=bool(sys.argv[3:]))
