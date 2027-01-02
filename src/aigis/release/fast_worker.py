"""Private process entry point for a single, operator-bound desktop session.

Only short per-workspace job identifiers travel through stdin. The supervisor
owns all directories and removes each request after verifying its receipt.
The engines use different pinned NumPy versions and thread settings.
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import sys
from time import perf_counter

from research.phase20.interface import checked_json, encode, write_new
from .installation import Installation, check_sources, file_sha

KINDS = ("encoder", "receiver", "order", "panel")


def _scans(folder, header):
    """Consume this request's verified historical reads before deleting the scratch."""
    import numpy as np

    path = folder / "read.json"
    if file_sha(path) != header:
        raise ValueError("Mismatched historical reader transfer.")
    info = checked_json(path.read_bytes())
    if info["phase"] != file_sha(folder / "phase.json") or len(info["parts"]) > 5:
        raise ValueError("Historical reader transfer has the wrong parent.")
    for i, pin in enumerate(info["parts"]):
        p = folder / f"read-{i}.npz"
        if file_sha(p) != pin:
            raise ValueError("Corrupt historical scan.")
        with np.load(p, allow_pickle=False) as part:
            yield (info["signature"], part["fp"], part["summary"], part["local"],
                   info["posterior"], part["valid"], part["posterior"])


class Worker:
    def __init__(self, kind, settings, work):
        self.kind, self.work, self.config = kind, work, settings
        self.model = self.scorer = None
        self.startup = {}
        config = Path(settings["admission"])
        options = checked_json(config.read_bytes())
        caches = settings["cache"]

        def bundle(key):
            data = caches[key]
            return dict(cache=Path(data["path"]), cache_sha256=data["sha256"])

        if (file_sha(config) != settings["admission_sha256"]
                or file_sha(config.parent / "verified.json") != options["verified_sha256"]):
            raise ValueError("The installed model manifest changed.")
        if kind != "panel":
            chem = Path(options["chemistry_python"]).parents[1] / "Lib/site-packages"
            if str(chem) not in sys.path:
                sys.path.append(str(chem))
        check_sources()
        if kind == "encoder":
            from .fast_encoder import FastEncoder
            self.model = FastEncoder(config, scratch=work, compact=settings["compact"],
                                     **bundle("encoder"))
        elif kind in ("receiver", "order"):
            from .fast_order import Order, context
            self.t = context(config, work, prepare=kind == "receiver")
            files = checked_json((config.parent / "verified.json").read_bytes())["files"]
            if kind == "receiver":
                from .fast_receiver import Receiver
                self.model = Receiver(self.t, verified=files, overlap=True, **bundle("receiver"))
                self.startup = dict(self.model.startup)
            else:
                dll = Path(caches["projection"]["path"])
                if file_sha(dll) != caches["projection"]["sha256"]:
                    raise ValueError("The signed projection kernel changed.")
                self.model = Order(self.t, verified=files, library=dll, **bundle("panel"))
                self.model.warm()
                self.startup = dict(self.model.timings)
        elif kind == "panel":
            from .worker import _worker_scratch
            _worker_scratch(work)
            from .fast_panel import FastPanel
            self.installation = Installation.read(work / "operator.json")
            self.model = FastPanel(self.installation, work=work, **bundle("panel"))
            self.startup = dict(self.model.timings)
        else:
            raise ValueError("Invalid desktop component.")

    @staticmethod
    def trim():
        """Relinquish idle pages of this worker only. File mappings remain valid."""
        import ctypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.K32EmptyWorkingSet.argtypes = [ctypes.c_void_p]
        kernel.K32EmptyWorkingSet.restype = ctypes.c_int
        if not kernel.K32EmptyWorkingSet(kernel.GetCurrentProcess()):
            raise ctypes.WinError(ctypes.get_last_error())

    def run(self, job, command):
        source = job / "request.json"
        if command.startswith("prefetch"):
            touched = self.model.prewarm(extra=command == "prefetch_all")
            return dict(stages=dict(hint_bytes=touched))
        if self.kind == "encoder":
            if command == "shed":
                self.model.shed(graphs=True)
                return {}
            seal = self.model.encode(source, job / "prefix")
            info = self.model.last_stats
            stages = dict(info["stages"])
            stages.update({k: info[k] for k in ("graph_storage", "gpu_scans", "captured_heads", "compact_graphs",
                                                "overlapped_upload_seconds") if k in info})
            return dict(seal=seal, stages=stages)
        if self.kind == "panel":
            return self._panel(job)
        from .historical import _request
        _, req = _request(source)
        seal = file_sha(job / "prefix/receipt.json")
        if self.kind == "receiver":
            from .fast_order import bound
            with bound(self.t, job):
                self.model.prepare(self.t, req, job / "prefix", seal, defer=True)
            stages = dict(self.model.timings)
            if self.model.gpu is not None:
                stages.update(finite_device=self.model.gpu.reason, cuda_blocks=self.model.gpu.blocks)
            return dict(seal=file_sha(job / "molecular.json"), stages=stages)
        meta = checked_json((job / "parent.json").read_bytes())
        if meta["seal"] != file_sha(job / "molecular.json"):
            raise ValueError("Molecular input changed before admission.")
        values = self.model.run(job, req, seal, deferred=True, integrated=meta["integrated"])
        return dict(stages=values, scan=file_sha(job / "read.json"))

    def _panel(self, job):
        from .contracts import read_request
        from .fast_panel_response import FastResponse

        _, req = read_request(job / "public.json")
        self.installation.accepts(req)
        item = checked_json((job / "admission.json").read_bytes())
        scans = reuse = None
        if item.get("scan"):
            from .fast_overlap import receive
            scans, pin, rows = receive(_scans(job, item["scan"]))
            reuse = pin, rows
        start = perf_counter()
        if req.response and self.scorer is None:
            self.scorer = FastResponse(self.installation, self.work)
        load = perf_counter() - start
        scorer = self.scorer if req.response else None
        result = self.model.predict(req, admission=item["ledger"], scorer=scorer, scans=scans,
                                    posterior=reuse)
        values = dict(self.model.timings)
        values.update(shared_rows=self.model.reused_rows, panel_hit=self.model.cache_hit,
                      response_load=load)
        if scorer:
            values.update(scorer.timings, response_hit=scorer.cache_hit)
        write_new(job / "forecast.json", encode(result))
        return dict(stages=values, forecast=file_sha(job / "forecast.json"))

    def close(self):
        if self.scorer:
            self.scorer.close()
        if self.model and hasattr(self.model, "close"):
            self.model.close()


def main():
    channel = os.dup(sys.stdout.fileno())
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    work = Path.cwd().resolve()
    if (os.name != "nt" or not __debug__ or os.getenv("PBS_JOBID")
            or sys.argv[1:] not in [[name] for name in KINDS]
            or work.name != sys.argv[1] or not work.parent.name.startswith("aigis-local-")):
        raise RuntimeError("Private worker requires its desktop supervisor.")
    settings = checked_json((work / "runtime.json").read_bytes())
    began = perf_counter()
    service = Worker(work.name, settings, work)
    try:
        write_new(work / "ready.json", encode(dict(seconds=perf_counter() - began,
                                                    stages=service.startup)))
        os.write(channel, b"+")
        for line in sys.stdin.buffer:
            match = re.fullmatch(rb"(run|shed|trim|prefetch|prefetch_all) (request-[a-f0-9]{32})\n", line)
            if not match:
                raise ValueError("Invalid local command.")
            job = work.parent / match[2].decode("ascii")
            action = match[1].decode("ascii")
            if (job.is_symlink() or job.resolve(strict=True).parent != work.parent
                    or (action == "shed" and work.name != "encoder")
                    or (action.startswith("prefetch") and work.name != "receiver")):
                raise ValueError("Unexpected private instruction.")
            if action == "trim":
                service.trim()
                os.write(channel, b"+")
                continue
            result = service.run(job, action)
            write_new(job / f"{work.name}-{action}.json", encode(result))
            del result, job
            os.write(channel, b"+")
    finally:
        service.close()
        os.close(channel)


if __name__ == "__main__":
    main()
