"""CPU stages of the Windows specialist. Each worker has a private scratch folder.

Only the enumerated, signed functions are imported from the research releases.
Their batch drivers and job-specific directory setup never run on the laptop.
"""
from __future__ import annotations

import ast
from contextlib import contextmanager
import ctypes
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import tempfile
from types import ModuleType, SimpleNamespace as NS


TRUSTED = "265d00aa4cfd92fb6e936c913558269c01bd9f6edc405453c64a8506ea7bb716"
FINISH = "0426a28b3bc76e0301ca3421ff6b781aca77ce0191d5836c21e6f3ca8dfea3df"
COHORT = "00271c9e94577cc5f43e5721cf55b6d5b6745cef2b2fa57d2b7f818526376131"
CLOCK = time.monotonic()


def _sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _status(*parts):
    import psutil
    free = psutil.virtual_memory().available / 2**30
    print(round(time.monotonic() - CLOCK, 2), *parts, f"{free:.2f} GiB available", flush=True)


def _functions(name, file, pin, names, scope, *, constants=()):
    """Load a named subset from the exact private release, with desktop globals.

    Device and result-directory bindings belong to this process. No edits to
    the installed releases, no scheduler credentials or fabricated job IDs.
    """
    raw = Path(file).read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin or name in sys.modules:
        raise ValueError("Incompatible specialist component " + name)
    port = ModuleType(name)
    port.__file__ = str(file)
    port.__dict__.update(scope)
    subset = []
    for node in ast.parse(raw, filename=str(file)).body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names:
            subset.append(node)
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name) and node.targets[0].id in constants):
            subset.append(node)
    tree = ast.Module(body=subset, type_ignores=[])
    exec(compile(tree, str(file), "exec", dont_inherit=True), vars(port))
    if not all(hasattr(port, k) for k in (*names, *constants)):
        raise RuntimeError("Incomplete specialist component " + name)
    sys.modules[name] = port
    return port


def _bridge(root, folder, work, threads):
    import numpy as np

    xxii = root / "XXII"
    package = xxii / "releases/3e1c49a2075f18ff/engineering/native23"
    operator = xxii / "releases/a7712c17ad80d8a1/engineering/operator26b"
    sys.path[:0] = [str(operator), str(package)]
    t = _functions(
        "trusted18", package / "trusted18.py", TRUSTED,
        ("sha", "pin", "note", "sig", "get", "asset", "ledger", "registry", "fresh_index",
         "emit", "write_stage", "read_stage", "stage_helpers"),
        dict(Path=Path, hashlib=hashlib, json=json, time=time, os=os, sys=sys, np=np, ROOT=xxii,
             XX=root / "XX", THREADS=threads, TMP=work, DEST=folder, PROGRAM=package,
             BASIS=xxii / "releases/8b6fc5cfdad68bf7/integration/proto11",
             eq=np.testing.assert_array_equal, log=_status),
        constants=("ASSETS", "IDENTITY", "RELEASE", "SERVICE", "ARMS"),
    )
    def driver(*args, **kwargs):
        raise RuntimeError("Batch jobs cannot run in the desktop worker.")
    common = ModuleType("common26")
    common.PILOT = False
    common.requests = common.Timing = driver
    sys.modules["common26"] = common
    return t


def _study_release(tag):
    """Resolve only the private Windows study modules from the inventory."""
    pins = {
        "2d09b765f7d9dd42": "2d09b765f7d9dd4209deeacf687c8a7745f2b9b26e8b5ded2d359323e75f366e",
        "2d3752026daac012": "2d3752026daac012daedb68ace60c3d9d8d1a0e71a25e16695434472c634029a",
        "5057377dcf3a0b3d": "5057377dcf3a0b3d28d1f2d73b7d753b67d966c52773000b9c7b4cba8dab5a98",
        "8bc3f39a4814f268": "8bc3f39a4814f2688e691a7078765fcf371ce0f436f4da55d97bc50ba97830e6",
        "bfc06e1d2ff77c9b": "bfc06e1d2ff77c9bf3801eb215747f19d8af1f00a5c9d349aac5d9aed96216ed",
        "eecd6884b7e466a5": "eecd6884b7e466a57b5d18d2b510f40049f1e131da8daa0dd6ece523eea5d80e",
        "f8fa4b5adfd2444c": "f8fa4b5adfd2444c88995abc2d5492c22cc1fcdf349ad0df59f1902a49662431",
    }
    if os.name != "nt" or tag not in pins or os.environ.get("PBS_JOBID"):
        raise ValueError("Unknown desktop study release.")
    folder = Path(os.environ["XIX"]) / "releases" / tag
    card = folder / "SHA256SUMS"
    if _sha(card) != pins[tag]:
        raise ValueError("Unexpected study index.")
    for line in card.read_text(encoding="utf8").splitlines():
        pin, name = line.split("  ", 1)
        path = (folder / name).resolve(strict=True)
        if not path.is_relative_to(folder) or _sha(path) != pin:
            raise ValueError("Invalid study file.")
    sys.path.insert(1, str(folder / "joint"))
    return folder


def _receiver(runtime):
    import copy
    import numpy as np
    import torch
    from threadpoolctl import threadpool_limits
    import contract20
    study = ModuleType("confusion_source19")
    study.use = _study_release
    sys.modules[study.__name__] = study
    independent = runtime.parent / "independent"
    sys.path.insert(0, str(independent))
    return _functions(
        "raw_finish19", independent / "raw_finish19.py", FINISH,
        ("verified", "load_release", "Receiver", "stages"),
        dict(Path=Path, time=time, os=os, sys=sys, json=json, hashlib=hashlib, torch=torch,
             copy=copy, np=np, Box=NS, bridge=contract20.codec, threadpool_limits=threadpool_limits,
             ROOT=Path(os.environ["XIX"]), OPS=Path(os.environ["WORK"]),
             PRIOR=Path(os.environ["LAST"]), status=_status),
        constants=("SOURCE", "LIVE", "OFFICIAL", "RESOURCES", "ROSTER"),
    )


def _searches(runtime):
    """Keep the trained projections and checks, use native Windows OpenMP."""
    import numpy as np
    import torch
    import capture_ordinal20 as ordinal
    import capture_search20 as search

    if (_sha(runtime / "capture_search20.py") !=
            "4f717039de9582b1be9bcc4ed59f917735f126d3dc2b0700ff6f5134b88124e8"):
        raise ValueError("Unrecognized reference comparison code.")
    search.check(runtime / "capture_ordinal20.cpp", ordinal.KERNEL, lf=True)
    search.check(runtime / "capture_bits20.cpp", search.BITS, lf=True)
    native = Path(os.environ["AIGIS_NATIVE"])
    dose = ctypes.CDLL(str(native / "dose.dll")).all_doses
    dose.restype = ctypes.c_int
    dose.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 9
    ordinal.build = lambda: dose
    bits = ctypes.CDLL(str(native / "bits.dll")).intersections
    bits.restype = ctypes.c_int
    bits.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 3
    rng = np.random.default_rng(2383)
    a = rng.integers(0, 256, size=(7, 256), dtype="u1")
    b = rng.integers(0, 256, size=(997, 256), dtype="u1")
    hits = np.empty((len(a), len(b)), "u2")
    if bits(len(a), len(b), 3, a.ctypes.data, b.ctypes.data, hits.ctypes.data):
        raise RuntimeError("Bitset probe failed.")
    np.testing.assert_array_equal(hits, np.unpackbits(a[:, None, :] & b[None, :, :], axis=2).sum(2))

    class WindowsFinite(search.Finite):
        def __init__(self, resources, root, folder, signature, *, threads=3):
            from aigis.phase15.molecular.assets import Assets
            from aigis.phase17.ensemble import network
            check, need, pop = search.check, search.need, search.pop
            self.threads = threads
            need(os.name == "nt" and 1 <= threads <= 12, "Require Windows CPU scoring")
            reg = Assets(resources)
            check(runtime / "capture_null20.py", search.RANK, lf=True)
            check(runtime / "capture_population20.py", search.PROJECT, lf=True)
            self.summary = note = json.loads(check(folder / "summary.json", signature).read_bytes())
            need(note["source"] == search.PROJECT and note["training"] == pop.VIEWS
                 and note["population"] == pop.N and note["split"] == pop.SPLIT
                 and note["queries"] == 0 and note["events"] == 3188201
                 and not note["development_vectors"] and note["inputs"] == pop.SOURCE,
                 "Different historical model")
            hashes = note["outputs"]
            self.directory = folder
            self.net = network(check(root / "views_6523.pt", pop.VIEWS), "cpu")
            with np.load(check(folder / "centres.npz", hashes["centres.npz"])) as f:
                self.centres = {key: torch.from_numpy(f[key]) for key in ("learn", "graph")}
            self.library = {}
            for name, columns in (("graph", 2048), ("learn", self.net.c["latent"])):
                key = name + ".npy"
                arr = search.protected(check(folder / key, hashes[key]))
                need(arr.shape == (pop.N, columns) and self.centres[name].shape == (columns,),
                     "Different historical axes")
                self.library[name] = arr
            rows = pop.open_bank(reg).records()
            self.active = search.ActivityIndex.create(
                pop.N, pop.WIDTH, rows[:, 0], rows[:, 2], rows[:, 3], "cpu")
            self.eligible = torch.as_tensor(reg.axis()[0], dtype=torch.bool)
            self.kernel = bits
            self.bank = search.fingerprint_bank(root)
            self.count = search.vector_sum(self.bank)
            self.last = None

    search.Finite = WindowsFinite


def _counter(source, digest):
    if _sha(source) != digest:
        raise ValueError("Unknown packed-intersection kernel.")
    dll = Path(os.environ["AIGIS_NATIVE"]) / "counts.dll"
    kernel = ctypes.CDLL(str(dll))
    d, i = ctypes.c_void_p, ctypes.c_int
    kernel.totals.argtypes = i, d, d, i
    kernel.counts.argtypes = i, i, d, d, d, d, d, d, i
    kernel.counts.restype = kernel.totals.restype = None
    return kernel


@contextmanager
def _windows_kernels(root):
    """Bind the signed Phase XVIII searches to their native Windows builds."""
    folder = root / "XVIII/models/fixed"
    native = root / "WORK/native"
    libraries = {
        folder / "series/original/service/series.so": (
            "8730fbe0b14ba255d8bc6d6d845a72b773cf61a1176629f4f39f056eb2be6770", native / "series.dll"),
        folder / "observed/service/moments.so": (
            "987f1ad4ba4d3af0537190381b0027af1516c931a5643d6909d96586e5d6d604", native / "moments.dll"),
    }
    original = ctypes.CDLL

    class WindowsLibrary(original):
        def __init__(self, name, *args, **kwargs):
            if isinstance(name, (str, Path)) and Path(name) in libraries:
                pin, windows = libraries[Path(name)]
                if _sha(name) != pin:
                    raise ValueError("Unknown historical search implementation.")
                name = str(windows)
            super().__init__(name, *args, **kwargs)

    ctypes.CDLL = WindowsLibrary
    try:
        yield
    finally:
        ctypes.CDLL = original


def _prepare(t, req, prefix, seal, *, inspect_only=False):
    """Consume the exact frozen E bridge, keeping donor arithmetic tiled on Windows."""
    from .historical import _check_receipt
    from research.phase20.interface import digest
    import prepare26

    _check_receipt(req, prefix, seal)
    with prepare26.worker, _windows_kernels(t.XX.parent):
        service = prepare26.archive()
        runtime = Path(service.__file__).resolve().parent
        _receiver(runtime)
        import acquisition_tile20
        import packed_service20
        import serve20

        x = service.bridge(prefix, seal, req.smiles, digest(req.molecules()))
        t.eq(x["input_smiles"], req.smiles)
        _status("Validated frozen molecular bridge", req.size)
        if inspect_only:
            return
        # Use the signed tiled reader behind the resident implementation.
        # The persistent Linux worker also caches the donor tensors across
        # requests. Recomputing those tensors on demand keeps desktop RAM low.
        _searches(runtime)
        session = acquisition_tile20.Session(
            dict(mode="frozen", fold=None, threads=t.THREADS, local_policy="historical"))
        packed_service20.activate = lambda: _counter(
            runtime / "packed_intersection20.cpp", packed_service20.SOURCE)
        session.fast = packed_service20.install(session, t.THREADS)
        _status("Opened historical ranking models")
        packet, menus = session.predict(x)
        t.eq(session.ok, t.registry()["legacy_ok"])
        t.eq(packet.fp, x["fp"])
        serve20.validate(packet, menus, session.ok)
        # Admission consumes only the frozen mode, role and protein axis.
        # Release donor tensors and their reference cycles before loading it.
        session = NS(mode=session.mode, fold=session.fold, ok=session.ok.copy())
        gc.collect()
        _status("Scored molecular candidates")
        expert = prepare26.decide(session, packet, menus)
        if (expert.eligible & packet.blocked).any():
            raise ValueError("Historical identity exclusion failed.")
        fields = dict(fp=packet.fp, smiles=x["input_smiles"], axis=session.ok.nonzero()[0],
                      allowed=~packet.blocked, expert=expert.eligible, blocked=packet.blocked,
                      base=expert.order, initial=menus["registered_dominance"],
                      admitted=menus["registered_dominance_admitted"],
                      native=menus["registered_dominance_native"], ids=packet.native,
                      utility=packet.components["registered"][1])
        if req.mode == "Joint Prediction":
            fields.update(primary=packet.primary, distant=packet.distant,
                          **{"raw__" + k: v for k, v in packet.raw.items()},
                          **{"order__" + k: menus[k] for k in (
                              "average_ordering", "graph", "paired_distant", "registered_dominance")})
        t.write_stage(fields, model="historical", mode=req.mode, n=req.size,
                      request_sha256=req.raw_sha256, labels=0, role="fresh", bridge=seal)
        _status("Prepared historical expert offers", int(expert.eligible.sum()))


def _read(t, req, seal):
    first = t.sha(t.DEST / "phase.json")
    x, meta = t.read_stage(first)
    if (meta["request_sha256"] != req.raw_sha256 or meta["mode"] != req.mode
            or meta["labels"] != 0 or meta["n"] != req.size or meta["role"] != "fresh"
            or meta["bridge"] != seal or meta["model"] != "historical"):
        raise ValueError("Mismatched molecular input.")
    t.eq(x["smiles"], req.smiles)
    t.eq(x["axis"], t.registry()["legacy_ok"].nonzero()[0])
    t.eq(x["allowed"], ~x["blocked"])
    return x, meta, first


def _joint(t, req, seal):
    import supply26
    _, _, first = _read(t, req, seal)
    supply26.cast(req, first)


def _windows_scratch(work):
    # Signed native kernels use TemporaryDirectory around a loaded DLL, which
    # Windows locks until process exit. Only these scratch directories defer
    # cleanup. The supervisor owns and removes the enclosing job directory.
    temporary = tempfile.TemporaryDirectory

    def scoped(*args, **kwargs):
        prefix = kwargs.get("prefix", "")
        if (isinstance(prefix, str) and prefix.startswith(
                ("scan20_", "adapt20_", "dual20_", "paircontrast_", "bridge20_", "incidence20_"))
                and Path(kwargs.get("dir") or work).resolve().is_relative_to(work)):
            kwargs["ignore_cleanup_errors"] = True
        return temporary(*args, **kwargs)

    tempfile.tempdir = str(work)
    tempfile.TemporaryDirectory = scoped


def _environment(config, folder, work, threads):
    setup = json.loads(Path(config).read_bytes())
    root = Path(setup["assets"]).resolve(strict=True)
    chemistry = Path(setup["chemistry_python"]).resolve(strict=True)
    sys.path.append(str(chemistry.parents[1] / "Lib/site-packages"))
    if not 1 <= threads <= 12:
        raise ValueError("Unknown desktop operation.")
    _windows_scratch(work)
    for label in ("WORK", "LAST", "XVIII", "XIX", "XX", "XXII"):
        os.environ[label] = str(root / label)
    os.environ.update(
        RUN=str(root / "XVIII"), BEN=str(work / "ben"), CZ=str(work / "cz"),
        BIO=str(root / "BIO"), OLD=str(work / "old"), EXP=str(work / "exp"),
        SCR=str(work), TMPDIR=str(work), TMP=str(work), TEMP=str(work), SLOT="1",
        THREADS=str(threads), OMP_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS="1",
        AIGIS_ROOT=str(root / "WORK/resources"), AIGIS_NATIVE=str(root / "WORK/native"),
        AIGIS_NOMINATION_PYTHON=str(chemistry), FIT_PY=str(chemistry),
        EXCHANGE=str(folder), DELIVERY=str(folder), FAST_CPU="no", CUDA_VISIBLE_DEVICES="-1")
    return root


def _run():
    if os.name != "nt" or not __debug__ or os.environ.get("PBS_JOBID"):
        raise RuntimeError("Use an isolated Windows process with assertions enabled.")
    action, config, directory, receipt, nthreads = sys.argv[1:]
    folder = Path(directory).resolve(strict=True)
    threads = int(nthreads)
    if action not in ("inspect", "prepare", "joint", "finish", "admit", "offers"):
        raise ValueError("Unknown desktop operation.")
    work = Path(tempfile.mkdtemp(dir=folder, prefix="scratch-" + action + "-"))
    root = _environment(config, folder, work, threads)
    from .historical import _request
    from threadpoolctl import threadpool_limits
    import torch
    torch.set_num_threads(threads)
    if action not in ("prepare", "inspect"):
        torch.set_num_interop_threads(1)
    _, req = _request(folder / "request.json")
    t = _bridge(root, folder, work, threads)
    _status("Local CPU", action, req.mode, req.size)
    with threadpool_limits(1, user_api="blas"):
        if action in ("prepare", "inspect"):
            _prepare(t, req, folder / "prefix", receipt, inspect_only=action == "inspect")
        elif action == "joint":
            _joint(t, req, receipt)
        elif action == "offers":
            _check_models(t)
        else:
            _finish(t, req, receipt, root, integrated=action == "admit")
    _status("Completed", action)


def _order(t, method, chosen, x, first, info, root):
    """Apply the portable, role-free ordering with the same candidate provenance."""
    from .ordering import order
    if method not in ("independent", "community") or not len(chosen):
        return first, first
    receipt = info.get("candidate_packet")
    if (not receipt or receipt["recipe"] != "W_complete__companions" or receipt["labels"]
            or receipt["candidates"] != len(chosen)):
        raise ValueError("The final specialist did not supply a complete offer packet.")
    packet = t.DEST / ("mono112.npz" if method == "independent" else "source92.npz")
    arrays = t.get(packet, receipt["packet"])
    t.eq(arrays["initial"], first)
    t.eq(arrays["q"], chosen)
    t.eq(arrays["text"], x["smiles"][chosen])
    t.eq(arrays["axis"], x["axis"])
    t.eq(arrays["ids"], x["ids"][chosen])
    parent, ranked = order(root / "ORDER", packet, offers_sha256=receipt["packet"],
                           community=method == "community", threads=t.THREADS)
    if method == "independent":
        t.eq(parent, first)
    else:
        t.eq(parent[:, :3], first[:, :3])
    return parent, ranked


def _check_models(t):
    import finish26
    finish26.helpers()
    t.registry()
    finish26.full_screen()
    finish26.package()
    finish26.response(False)
    _status("Verified identity, policy and response models")
    finish26.installed()
    _status("Opened related-target admission models")


def _eligible_graph(graph):
    """Select the checked peer graph only after alias and identity clearance."""
    def select(smiles, fp, enabled, threads, scheme):
        screened = graph(smiles, fp, enabled, threads, "ordinary")
        if scheme == "ordinary" or len(screened.representatives) < 23:
            return screened
        deep = graph(smiles, fp, enabled, threads, scheme)
        if ((deep.enabled != screened.enabled).any()
                or (deep.representatives != screened.representatives).any()):
            raise ValueError("Approved chemical voters changed between library policies.")
        return deep
    return select


def _finish(t, req, seal, root, *, graph_fn=None, integrated=False):
    from dataclasses import replace
    import numpy as np
    from .provider import admission_method, method, historical_result
    from research.phase20.interface import INDEPENDENT, JOINT

    if integrated and req.mode != JOINT:
        raise ValueError("Only an integrated Joint request can use the eligible voter policy.")
    route = method(req)
    voters = None
    x, meta, stage = _read(t, req, seal)
    allowed = x["allowed"].copy()
    config = root / "XXII/releases"
    scheme, graph = None, None
    if req.mode == JOINT:
        y, detail = t.read_stage(t.sha(t.DEST / "supply.json"), "supply")
        if (detail["parent"] != stage or detail["labels"] != 0
                or np.any(y["allowed"] & ~allowed)):
            raise ValueError("Joint response does not belong to this request.")
        allowed &= y["allowed"]
        x.update(previous=y["previous"], current=y["current"], supply=y["current"],
                 either=y["either"])
        path = config / "15b8e3219a07a54a/engineering/fresh92"
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
        from issue52 import compute
        scheme = "ordinary" if route == "joint" else "atom22"
        graph = graph_fn or _functions("desktop_graph", path / "worker52.py", COHORT,
                                       ("graph",), dict(np=np, NS=NS)).graph
        if integrated:
            graph = _eligible_graph(graph)
    else:
        x["current"] = x["admitted"]
        path = config / "fa772f52e5e8548a/engineering/rival112"
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
        from issue112 import compute
    if Path(sys.modules[compute.__module__].__file__).resolve().parent != path:
        raise ValueError("Unexpected specialist policy.")
    request = NS(req=req, x=x, allowed=allowed, legacy=True, meta=meta)
    routes, enabled, info = compute(request, scheme, graph)
    if enabled.shape != (req.size,) or (enabled & ~allowed).any():
        raise ValueError("Invalid specialist eligibility.")
    if integrated:
        voters = info.get("screening", {}).get("voters", 0)
        route = admission_method(req, voters)
        if voters == 1:
            # The Joint policy has a different molecular parent even with no
            # usable peers. Rerank the single cleared owner using the existing
            # Independent policy. Keep every identity veto and the full request.
            path = config / "fa772f52e5e8548a/engineering/rival112"
            if str(path) not in sys.path:
                sys.path.insert(0, str(path))
            from issue112 import compute as molecular
            if Path(sys.modules[molecular.__module__].__file__).resolve().parent != path:
                raise ValueError("Unexpected molecular policy.")
            allowed = enabled.copy()
            x["current"] = x["admitted"]
            single = NS(req=replace(req, mode=INDEPENDENT), x=x, allowed=allowed, legacy=True, meta=meta)
            routes, enabled, info = molecular(single, None, None)
            if not np.array_equal(enabled, allowed):
                raise ValueError("Single-voter molecular eligibility changed.")
    chosen = np.flatnonzero(enabled)
    _status("Specialist", route, "eligible", len(chosen))
    catalogue = t.registry()["legacy_acc"]
    if len(chosen):
        initial = routes["W_complete__companions"][enabled[allowed]]
        parent, final = _order(t, route, chosen, x, initial, info, root)
    results = [dict(query_id=key, status="upstream_only" if allowed[i] else "overlap_guard",
                    targets=[], parent=[]) for i, key in enumerate(req.ids)]
    for j, i in enumerate(chosen):
        results[i].update(status="eligible", parent=catalogue[parent[j]].tolist(),
                          targets=catalogue[final[j]].tolist())
    record = dict(input=req.raw_sha256, bridge=seal, method=route, phase=stage, labels=0,
                  execution="windows-local", strategy="W_complete__companions", role="fresh",
                  issued=len(chosen), parent_and_order_sha256=t.sig(np.frombuffer(
                      json.dumps(results, sort_keys=True).encode(), dtype=np.uint8)))
    if req.mode == JOINT:
        record["joint"] = t.sha(t.DEST / "supply.json")
    if integrated:
        record["approved_voters"] = voters
    if info.get("candidate_packet"):
        record["offers"] = info["candidate_packet"]["packet"]
    proof = t.emit(t.DEST / "proof.json", record)
    packet = dict(schema="aigis-h-provider-v1", method=route, request_sha256=req.raw_sha256,
                  proof_sha256=proof, results=results)
    historical_result(req, packet, voters=voters)
    t.emit(t.DEST / "reply.json", packet)


if __name__ == "__main__":
    _run()
