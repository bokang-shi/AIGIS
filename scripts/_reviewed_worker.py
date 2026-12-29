"""Private CPU subprocess for reviewed_batch.py. Use the launcher for all validation."""
from __future__ import annotations

import importlib
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace

from research.phase20 import backends, reviewed
from research.phase20.interface import (
    JOINT, Request, checked_json, digest, encode, ranked, write_new,
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def build(joint, paths):
    import torch

    threads = int(os.environ["THREADS"])
    require(1 <= threads <= 8 and os.environ.get("CUDA_VISIBLE_DEVICES") == "-1", "Use the private CPU worker.")
    root = Path(os.environ["XVIII"]).resolve(strict=True)
    source = root / "releases" / reviewed.RELEASE
    site = Path(os.environ["SIGNED_SITE"]).resolve(strict=True)
    require(Path(reviewed.__file__).resolve().is_relative_to(site)
            and reviewed.sha(source / "SHA256SUMS") == reviewed.CHECKS
            and reviewed.sha(source / "community" / "predict18.py") == reviewed.PROGRAM,
            "Unexpected reviewed installation.")
    require("aigis" not in sys.modules and "paths18" not in sys.modules,
            "Use a fresh auxiliary interpreter.")
    backend = importlib.import_module("predict18")
    require(Path(backend.__file__).resolve() == source / "community" / "predict18.py",
            "Unexpected prediction source.")
    backend.check_code()
    require(backend.SIGNED == backends.REVIEWED_BUNDLES["response"]
            and backend.PACK == backends.PEER_GRAPH, "Unexpected response or graph bundle.")
    torch.set_num_threads(threads)
    start = time.monotonic()
    models = root / "workstation"
    app, adapter = backend.live.build(root, models / "renewal", threads)
    engine = None
    factory = backend.response.Response
    if joint:
        identity = sys.modules["joint_broad_identity18"]
        alias = Path(identity.__file__).resolve()
        original = root / "publication/bundles/library-2854b6ff99e84e7c/code/evaluation/joint_broad_identity18.py"
        require(alias == original and reviewed.sha(alias)
                == "d7de898edb0b8113c91f0cdd5b5182314945f09afa372dcd7056d2a5482a9690",
                "Unexpected identity resolver.")
        graph = importlib.import_module("portable_graph18")
        require(Path(graph.__file__).resolve() == source / "community" / "portable_graph18.py"
                and graph.identity is identity, "Unexpected peer graph implementation.")
        engine = graph.Consensus(models / "community", backend.PACK, adapter, backend.SIGNED)
        factory = graph.capture(factory)
    service = factory(models / "residual", backend.SIGNED, root / "inputs/training/prints.npy", adapter)
    setup = dict(joint=joint, graph=backend.PACK if joint else None,
                 parent=backend.live.PARENT, update=backend.live.PACK, residual=backend.SIGNED,
                 model_seconds=round(time.monotonic() - start, 3))
    write_new(Path("setup.json"), encode(setup))
    return SimpleNamespace(backend=backend, app=app, adapter=adapter, service=service, engine=engine,
                           paths=paths, annotator=None)


def compute(worker, request):
    """Keep all mutable request state local, including transient graph evidence."""
    joint = request.mode == JOINT
    require(not joint or worker.engine is not None, "Joint Prediction was not prepared.")
    backend = worker.backend
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / "request.tsv"
        write_new(source, request.tsv())
        items = worker.app.parent.reader(source)
        try:
            rows = backend.rank(worker.app, worker.adapter, worker.service,
                                worker.engine if joint else None, items, request.route)
        finally:
            if hasattr(worker.service, "cache"):
                worker.service.cache.clear()
    for (identifier, _), record in zip(items, rows, strict=True):
        require(record["query_id"] == identifier and len(set(record["order"])) == len(record["order"]) == 10
                and [x["uniprot"] for x in record["ranked"]] == record["order"], "Unaligned target order.")
    packet = dict(mode=request.mode, architecture="1.0", development=True, through=2024, catalogue=20429,
                  strategy=request.route, rows=len(rows), eligible=sum(row["response_eligible"] for row in rows),
                  with_peers=sum(row["peer_eligible"] for row in rows), parent=backend.live.PARENT,
                  update=backend.live.PACK, response=backend.SIGNED, graph=backend.PACK if joint else None,
                  source=reviewed.PROGRAM, release=reviewed.RELEASE, input_sha256=digest(request.tsv()),
                  results=rows)
    raw = encode(packet)
    ordered, details = backends.reviewed_rows(request, checked_json(raw))
    if request.response and worker.annotator is None:
        from research.phase20.response import MixedResponseScorer
        worker.annotator = MixedResponseScorer(**worker.paths, chemistry_python=os.environ["FIT_PY"])
    forecast = ranked(request, ordered, details, worker.annotator if request.response else None)
    return encode(forecast), digest(raw)


def issue(worker, index, expected):
    started = time.monotonic()
    body = checked_json(Path(f"input-{index:04d}.json").read_bytes())
    request = Request.parse(body, chemistry_python=os.environ["FIT_PY"])
    require(request.raw_sha256 == expected and request.coverage == "reviewed"
            and 1 <= request.size <= 512 and request.route in ("balanced", "tail", "selective"),
            "Invalid prepared request.")
    payload, raw = compute(worker, request)
    write_new(Path(f"forecast-{index:04d}.json"), payload)
    row = dict(request=expected, forecast=digest(payload), raw=raw, seconds=round(time.monotonic() - started, 3))
    write_new(Path(f"result-{index:04d}.json"), encode(row))


def main():
    require(__debug__ and os.environ.get("PBS_JOBID") and Path.cwd() == Path(os.environ["TMPDIR"]),
            "Use the scheduled parent launcher.")
    channel = os.dup(sys.stdout.fileno())
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    try:
        plan = checked_json(Path("plan.json").read_bytes())
        worker = build(plan["with_joint"], plan["response"])
        for index, expected in enumerate(plan["requests"], 1):
            issue(worker, index, expected)
            os.write(channel, b"+")
    finally:
        os.close(channel)


if __name__ == "__main__":
    main()
