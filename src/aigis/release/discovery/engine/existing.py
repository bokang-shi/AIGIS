"""Reproduce the Agreement panel in a separate process for recognised parents.

Only this child permits overlap. Preserve the unmodified withholding flags for
comparison with the ordinary task and validate the submitted fingerprints.
"""

from pathlib import Path
import argparse, json, time, os, sys, subprocess, tempfile, hashlib, csv
from unittest.mock import patch
import numpy as np


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("installation", type=Path)
    p.add_argument("queries", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--audit", action="store_true")
    p.add_argument("--joint", action="store_true")
    return p.parse_args()


def digest(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run(args):
    home = args.installation.resolve(strict=True)
    assert (
        args.output.resolve().parent == Path(os.environ["AIGIS_DISCOVERY_JOB"])
        and args.queries.resolve() != args.output.resolve()
    )
    args.output.mkdir(parents=True, exist_ok=True)
    assert not (args.output / "complete.json").exists(), "Use a new experiment directory."
    from aigis.release import installation

    inst = installation.Installation.read(home / "both.json")
    with tempfile.TemporaryDirectory(dir=args.output, prefix="worker-") as wk:
        env = inst.worker_env(Path(wk).resolve())
        env["PYTHONUNBUFFERED"] = "1"
        command = [
            sys.executable,
            "-B",
            "-P",
            str(Path(__file__).resolve()),
            str(home),
            str(args.queries.resolve()),
            str(args.output.resolve()),
            "--worker",
            "--batch",
            str(args.batch),
        ]
        if args.audit:
            command.append("--audit")
        if args.joint:
            command.append("--joint")
        subprocess.run(command, env=env, cwd=wk, check=True)


def allow_recognised(fp, clear):
    # Remove just the primary radius identity veto. Invalid/empty inputs still fail.
    if fp.ndim != 3 or fp.shape[1:] != (5, 256) or fp.dtype != np.uint8:
        raise ValueError("Invalid fingerprints")
    if clear.shape != (len(fp),) or clear.dtype != bool:
        raise ValueError("Invalid mask")
    return clear & (fp[:, 0].sum(1) > 0)


def molecular_panel(panel, request, audit=False):
    from aigis.release import established
    from aigis.release.fast_panel import compiled_readers, _geometry
    from research.phase20 import direct, candidate
    from threadpoolctl import threadpool_limits

    model = panel.models
    mo = model.molecule
    joint = request.mode == "Joint Prediction"
    fp = mo.generator.chemistry(list(request.smiles))
    raw, neutral = model.app.origin.aliases.keys(request.smiles, fp)
    good = np.ones(len(raw), bool)
    a = direct.clearance(raw, neutral, fp, model.history)
    b = candidate.screening(model.root, raw, neutral, fp, good)
    c = mo.scanner.authorize(fp, good)
    d = model.primary.model.clear(fp)
    original = a & b & c & d
    if audit:
        guarded = panel.predict(request)
        states = [r["state"] for r in guarded["status"]]
        print("Unaltered panel", states[:12], flush=True)
        if not joint:
            assert np.array_equal(original, [s == "issued" for s in states])
    # Confine the overlap exception to this recognised-parent worker.
    with (
        threadpool_limits(1, user_api="blas"),
        compiled_readers(panel._bundle),
        _geometry(model, request),
        patch.object(mo.scanner, "authorize", side_effect=allow_recognised),
        patch.object(
            model.primary.model,
            "clear",
            side_effect=lambda rows: allow_recognised(rows, np.ones(len(rows), bool)),
        ),
    ):
        f = panel._search.offer(fp, raw, neutral, good, role="mean", batch=16)
        assert f.use.all() and np.array_equal(f.positions, np.arange(len(raw)))
        fields = model.primary.rank(f.fp, f.axis, f.head, f.names, f.posterior)
        candidates = fields.offers["assigned"]
        logits = fields.logits["assigned"]
        folder, pins = candidate.relay_sources()
        blend = candidate.local_sources(
            folder, {**pins, "combined_calibrations20.py": candidate.COMBINATION}, "combined_calibrations20"
        )
        molecular = blend.molecular
        mass, initial = molecular.payload(f, candidates, logits)
        np.testing.assert_array_equal(initial, fields.orders["assigned"])
        relay = molecular.relay
        base = relay.peers.controls.direct(f.head, f.names, f.posterior)
        out = dict(
            axis=f.axis,
            accession=np.asarray([model.names[int(t)] for t in f.axis]),
            raw=raw,
            neutral=neutral,
            fp=fp,
            history_clear=a,
            training_clear=b,
            gallery_clear=c,
            calibration_clear=d,
            unmodified=original,
            offers=candidates,
            logits=logits,
            initial=initial,
            mass=mass,
            posterior=base["protein"],
        )
        for k, v in base.items():
            if isinstance(v, np.ndarray) and v.shape == mass.shape:
                out["direct_" + k] = v
        if joint:
            network = relay.network(f, model.library.chooser)
            front, transport = network.front, relay.transport
            message = transport.advance(mass, front, transport.route(front, front))
            ranking = transport.mix(mass, front.trust, message)
            ranking[front.trust == 0] = mass[front.trust == 0]
            out.update(joint=ranking, trust=front.trust)
        if audit:
            selected = established._rank(f, model.library if joint else None, None, model, request=request)[
                0
            ]
            if not joint:
                np.testing.assert_array_equal(selected, initial)
            if not joint:
                approved = {
                    r["query_id"]: [t["accession"] for t in r["targets"]] for r in guarded["results"]
                }
                for i, key in enumerate(request.ids):
                    if key in approved:
                        assert [model.names[int(j)] for j in selected[i]] == approved[key]
            print(
                "Internal order replayed",
                selected.shape,
                "veto counts",
                [int((~k).sum()) for k in (a, b, c, d)],
                flush=True,
            )
        assert out["offers"].shape == (len(raw), 112) and out["posterior"].shape == (len(raw), 2117)
        for k, v in out.items():
            if v.dtype.kind == "f" and not np.isfinite(v).all():
                raise ArithmeticError(k)
        return out


def worker(args):
    from aigis.release import installation, fast_runtime, __version__
    from aigis.release.worker import _worker_scratch
    from aigis.release.fast_panel import FastPanel
    from research.phase20.direct import KernelRequest

    t0 = time.perf_counter()
    _worker_scratch(Path.cwd())
    installation.check_sources()
    home = args.installation
    inst = installation.Installation.read(home / "both.json")
    cache = fast_runtime.Cache.load(home / "runtime.json", home / "both.json", home / "specialist.json")
    slot = cache.records["panel"]
    panel = FastPanel(inst, work=Path.cwd(), cache=Path(slot["path"]), cache_sha256=slot["sha256"])
    print("Verified Agreement panel", panel.timings, flush=True)
    with args.queries.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    assert len(rows) > 0 and len({r["query_id"] for r in rows}) == len(rows)
    assert all(set(r) == {"query_id", "smiles"} for r in rows)
    assert not args.joint and 1 <= len(rows) <= 16 and args.audit
    spec = dict(
        release=__version__,
        input_sha256=digest(args.queries),
        runtime_sha256=cache.sha256,
        implementation=digest(__file__),
        rows=len(rows),
        joint=args.joint,
        batch=args.batch,
        variation="Original signed Agreement, identity veto lifted for measurement completion only",
    )
    (args.output / "spec.json").write_text(json.dumps(spec, indent=2))
    ledger = []
    for i in range(0, len(rows), args.batch):
        t = time.perf_counter()
        block = rows[i : i + args.batch]
        req = KernelRequest.parse(
            dict(
                mode="Joint Prediction" if args.joint else "Independent Prediction",
                coverage="established",
                objective="balanced",
                response=False,
                queries=block,
            )
        )
        cache.check()
        file = args.output / f"block-{i:06d}.npz"
        stamp = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
        if file.exists():
            with np.load(file) as saved:
                assert str(saved["signature"]) == stamp
        else:
            out = molecular_panel(panel, req, args.audit)
            tmp = file.with_suffix(".part")
            with tmp.open("wb") as f:
                np.savez_compressed(f, **out, query_id=[r["query_id"] for r in block], signature=stamp)
            tmp.replace(file)
        ledger.append(
            dict(
                block=i,
                rows=len(block),
                file=file.name,
                sha256=digest(file),
                s=round(time.perf_counter() - t, 3),
            )
        )
        print(ledger[-1], flush=True)
    panel.close()
    (args.output / "complete.json").write_text(
        json.dumps(dict(**spec, blocks=ledger, total_s=time.perf_counter() - t0), indent=2)
    )


if __name__ == "__main__":
    opts = arguments()
    worker(opts) if opts.worker else run(opts)
