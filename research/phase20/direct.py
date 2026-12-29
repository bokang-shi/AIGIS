"""Private CPU inference for the direct molecular and shared-report research models."""
from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import importlib
import io
import os
from pathlib import Path
import subprocess
import sys

from .interface import (INDEPENDENT, JOINT, Request, checked_json, digest, encode,
                        ranked)
from .joint import check as validation

AXIS = "ac43e52d0b7d3bb5333cc9f14018ae96e1a656adf691f88028c7dd16128f2862"
HISTORY = "b4db33d19f5316423ecd0f77c5e9b280a3585f002c51446172b3c346d56bd953"
GUARD = "9af0a88f7f5147def0729f7f37cc22bac85df1b156ac22b1f566f5795160c77c"
SCHEMA = "aigis-research-direct-20.1"


class DirectRequest(Request):
    """Make the extra objective available only to this explicit private route."""
    @property
    def route(self):
        if self.objective == "selective":
            return "historical_neighbours"
        return super().route

    @classmethod
    def parse(cls, payload: dict, *, chemistry_python=None):
        if type(payload) is not dict or payload.get("objective") != "selective":
            return super().parse(payload, chemistry_python=chemistry_python)
        if payload.get("mode") != INDEPENDENT or payload.get("coverage") != "established":
            raise ValueError("Selective molecular ordering requires established Independent Prediction.")
        normal = super().parse(dict(payload, objective="balanced"), chemistry_python=chemistry_python)
        return replace(normal, objective="selective", raw_sha256=digest(encode(payload)))


class KernelRequest(DirectRequest):
    """The native kernel estimates a whole collection without the archival 160-row encoder."""

    established_limit = 512

    @classmethod
    def parse(cls, payload: dict, *, chemistry_python=None):
        if (type(payload) is not dict or payload.get("objective") != "selective"
                or payload.get("mode") != JOINT):
            return super().parse(payload, chemistry_python=chemistry_python)
        if payload.get("coverage") != "established":
            raise ValueError("Kernel selectivity requires the established catalogue.")
        validated = super().parse(dict(payload, objective="balanced"), chemistry_python=chemistry_python)
        return replace(validated, objective="selective", raw_sha256=digest(encode(payload)))


def check_profile(request: Request, *, kernel=False):
    if (kernel and isinstance(request, KernelRequest) and request.coverage == "established"
            and request.mode == JOINT and request.objective == "selective"):
        return
    if (request.coverage == "established" and request.mode == INDEPENDENT
            and request.objective == "selective" and isinstance(request, DirectRequest)):
        return
    if (request.coverage != "established" or request.objective != "balanced"
            or request.mode not in (INDEPENDENT, JOINT)):
        raise ValueError("This research route supports balanced established ranking or a selective molecular order.")


def axis(path: Path, order):
    data = validation.verify(path, AXIS).read_bytes()
    rows = csv.DictReader(io.StringIO(data.decode("utf-8")), delimiter="\t")
    names = {int(row["t"]): row["accession"] for row in rows if row["both"] == "True"}
    if (len(names) != 2117 or len(set(names.values())) != len(names)
            or list(names) != list(map(int, order))):
        raise ValueError("Unknown receptor mapping.")
    return names


def history():
    """Open only the two identity columns. No reference prediction or evaluation labels."""
    import numpy as np
    from rdkit import rdBase

    home = Path(os.environ["XVIII"]) / "models/fixed/series/original/service"
    spec = checked_json(validation.verify(home / "service.json", GUARD).read_bytes())
    if (spec["files"]["historical.npz"] != HISTORY or spec["engine"] != rdBase.rdkitVersion
            or spec["eligible"] != 2117):
        raise ValueError("Wrong historical identity index or chemistry engine.")
    with np.load(validation.verify(home / "historical.npz", HISTORY), allow_pickle=False) as data:
        kind, items = checked_json_index(str(data["_index"]))
        section, guard = dict(items)["guard"]
        if (kind, section) != ("dict", "dict"):
            raise ValueError("Invalid identity index.")
        bank = {k: data[slot] for k, (op, slot) in guard
                if k in ("key", "fingerprint") and op == "item"}
    for name, width in (("key", 14), ("fingerprint", 64)):
        column = bank[name]
        if (column.ndim != 1 or not len(column) or column.dtype != np.dtype(f"S{width}")
                or (column[:-1] > column[1:]).any()):
            raise ValueError("Invalid historical identity field.")
    return bank


def checked_json_index(text: str):
    # The fixed signed historical index encodes dictionaries as ordered key-value pairs.
    import json
    return json.loads(text)


def clearance(raw, neutral, fingerprints, bank):
    """Exact connectivity, uncharged connectivity and primary radius representation."""
    import numpy as np

    def matched(values, keys):
        pos = np.searchsorted(keys, values).clip(max=len(keys) - 1)
        return keys[pos] == values

    if len(raw) != len(neutral) or fingerprints.shape != (len(raw), 5, 256):
        raise ValueError("Invalid number of identity fields.")
    hashes = np.asarray([digest(row[0].tobytes()) for row in fingerprints], dtype="S64")
    return ~(matched(raw, bank["key"]) | matched(neutral, bank["key"])
             | matched(hashes, bank["fingerprint"]))


class ResponseWorker:
    """Optional torch environment. Communicate using pipes, without passing inputs as arguments."""

    def __init__(self, python, config):
        if not config or not python:
            raise ValueError("Configure the separate response interpreter and weights.")
        self.command = [str(python), "-B", "-m", "research.phase20.direct",
                        "--score-only", str(config), sys.executable]

    def annotate(self, smiles, targets):
        if not smiles:
            return []
        child = subprocess.run(self.command, input=encode(dict(smiles=smiles, targets=targets)),
                               stdout=subprocess.PIPE, check=True)
        return checked_json(child.stdout)["scores"]


def score_only(config, python):
    from .__main__ import response_model
    packet = checked_json(sys.stdin.buffer.read())
    scorer = response_model(Path(config), python)
    values = scorer.annotate(packet["smiles"], packet["targets"])
    sys.stdout.buffer.write(encode(dict(scores=values)))


def deliver_rows(req, positions, orders, names, stamp, scorer=None):
    """Return status for every input, and ten ranks only for rows that pass the guards."""
    positions = list(map(int, positions))
    if (positions != sorted(set(positions)) or not set(positions) <= set(range(req.size))
            or len(orders) != len(positions)):
        raise ValueError("Invalid released positions.")
    issued = replace(req, ids=tuple(req.ids[i] for i in positions),
                     smiles=tuple(req.smiles[i] for i in positions))
    joint = req.mode == JOINT
    effective = joint and stamp["voters"] > 1
    action = "shared_reports" if effective else "individual_protein"
    if req.objective == "selective":
        action = "historical_neighbours"
    if stamp.get("procedure") == "candidate-v2":
        action = "residual_relay" if effective else "molecular_residual"
    if stamp.get("procedure") in ("candidate-kernel", "candidate-average"):
        build = "average" if stamp["procedure"] == "candidate-average" else "kernel"
        action = build + ("_relay" if effective else "_residual")
        if req.objective == "selective":
            action += "_selective"
    rows = []
    for key, order in zip(issued.ids, orders, strict=True):
        rows.append(dict(query_id=key, identity_alert=False, applied=action,
                         evidence={"distinct_library_voters": stamp["voters"]},
                         targets=[dict(rank=j + 1, accession=names[int(t)],
                                       evidence={"ordering": action}) for j, t in enumerate(order)]))
    result = ranked(issued, rows, stamp, scorer)
    result.update(schema=SCHEMA, canonical_input_sha256=digest(req.tsv()),
                  issued_input_sha256=digest(issued.tsv()),
                  delivery="direct_joint" if joint else "direct_independent",
                  status=[dict(query_id=k, state="issued" if i in positions else "overlap_guard")
                          for i, k in enumerate(req.ids)])
    result["notice"] += (" Ranks are withheld on identity overlap. Only accepted rows can vote."
                         " Joint Prediction falls back to the molecular order with fewer than two voters.")
    return result


def predict(request: Request, path: Path, *, threads=2, batch=16, scorer=None,
            candidate_config=None, kernel=False, average_config=None):
    """One fresh private worker. No caller-provided identity mask or receptor nominations."""
    import numpy as np
    from threadpoolctl import threadpool_limits

    if (type(kernel) is not bool or
            sum((kernel, candidate_config is not None, average_config is not None)) > 1):
        raise ValueError("Choose one molecular calibration.")
    kernel = kernel or average_config is not None
    check_profile(request, kernel=kernel)
    projected = None
    enhanced = candidate_config is not None or kernel
    if enhanced:
        from . import candidate
        if not kernel and request.objective != "balanced":
            raise ValueError("The compressed model requires balanced ordering.")
        if type(threads) is not int or not 1 <= threads <= 20:
            raise ValueError("Candidate requires one to twenty CPU threads.")
        if average_config is not None:
            projected = candidate.bindings(average_config)
        paths = candidate.kernel_paths(os.environ["XX"]) if kernel else candidate.bindings(candidate_config)
    if type(threads) is not int or not 1 <= threads <= 32:
        raise ValueError("Invalid worker thread count.")
    if type(batch) is not int or not 1 <= batch <= 48:
        raise ValueError("Invalid molecular batch size.")
    source = Path(__file__).resolve().parent / "joint"
    validation.check(source, assets=True, instantiate=False)
    app = importlib.import_module("pair_service20")
    root = Path(os.environ["XX"])
    joint = request.mode == JOINT
    with threadpool_limits(1, user_api="blas"):
        if joint:
            library = app.Library(root, threads=threads)
            molecule = library.molecule
        else:
            model = app.bundle(root, app.DIRECT, app.FORECAST)
            molecule = app.origin.Forecasts(model, app.FORECAST, threads=threads)
        names = axis(path, molecule.axis)
        fp = molecule.generator.chemistry(list(request.smiles))
        raw, neutral = app.origin.aliases.keys(request.smiles, fp)
        approved = clearance(raw, neutral, fp, history())
        if enhanced:
            approved = candidate.screening(root, raw, neutral, fp, approved)
        f = molecule.offer(fp, raw, neutral, approved, role="mean", batch=batch)
        if (f.use & ~approved).any() or not np.array_equal(f.positions, np.flatnonzero(f.use)):
            raise ValueError("Invalid identity decisions.")
        order, voters, audit = [], 0, None
        if len(f.positions):
            scores = app.origin.controls.direct(f.head, f.names, f.posterior)["protein"]
            order = f.axis[app.origin.controls.propose(scores)]
            if request.objective == "selective" and not kernel:
                from .selectivity import Neighbours, KERNEL
                engine = Neighbours(molecule.scanner.sc)
                idx, audit = engine.rank(f.fp, f.posterior, f.names)
                audit.update(kernel=KERNEL, protected=3)
                chosen = f.axis[idx]
                np.testing.assert_array_equal(chosen[:, :3], order[:, :3])
                order = chosen
            if enhanced:
                scanner = None
                if request.objective == "selective":
                    from .selectivity import Neighbours, KERNEL
                    scanner = Neighbours(molecule.scanner.sc)
                    audit = dict(kernel=KERNEL, protected=3, contenders=48,
                                 method="weak_neighbour_molecular_spacing")
                order, voters = candidate.apply(f, library if joint else None, paths, threads,
                                                order, kernel=kernel, scanner=scanner, projected=projected)
            elif joint:
                comparison = library.apply(f)
                np.testing.assert_array_equal(comparison.orders["molecular"], order)
                order, voters = comparison.orders["reports"], int(comparison.voters)
    evidence = dict(sources=validation.SIGNATURE, mapping=AXIS, history=HISTORY, guard=GUARD,
                    molecular=app.FORECAST, shared=app.BINDING if joint else None,
                    voters=voters if joint else None, role="mean", submitted=request.size,
                    approved=len(f.positions), procedure="direct-protein-v1")
    if request.objective == "selective":
        evidence.update(procedure="direct-selective-v1", search=audit)
    if enhanced:
        evidence.update(procedure="candidate-v2", calibration=candidate.CALIBRATOR,
                        training_screen=candidate.TRAINING,
                        relay=candidate.CALIBRATED_RELAY if joint else None)
    if kernel:
        evidence.update(procedure="candidate-kernel", calibration=candidate.KERNEL_MODEL,
                        support=candidate.KERNEL_INDEX)
    if average_config is not None:
        evidence.update(procedure="candidate-average", projection=candidate.CALIBRATOR,
                        combination=candidate.COMBINATION)
    return deliver_rows(request, f.positions, order, names, evidence, scorer)


def main():
    from .__main__ import deliver
    if len(sys.argv) == 4 and sys.argv[1] == "--score-only":
        return score_only(*sys.argv[2:])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mapping", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--response-python")
    parser.add_argument("--response-config", type=Path)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--candidate-config", type=Path,
                        help="Private compressed molecular model. Requires balanced ordering.")
    choice.add_argument("--kernel-candidate", action="store_true",
                        help="Private molecular kernel. Supports balanced and selective ordering.")
    choice.add_argument("--average-config", type=Path,
                        help="Equal molecular mixture. Supply the compressed model directory configuration.")
    args = parser.parse_args()
    with_kernel = args.kernel_candidate or args.average_config is not None
    reader = KernelRequest if with_kernel else DirectRequest
    request = reader.parse(checked_json(args.request.read_bytes()))
    check_profile(request, kernel=with_kernel)
    worker = ResponseWorker(args.response_python, args.response_config) if request.response else None
    result = predict(request, args.mapping, threads=args.threads, batch=args.batch, scorer=worker,
                     candidate_config=args.candidate_config, kernel=args.kernel_candidate,
                     average_config=args.average_config)
    deliver(args.output, result)


if __name__ == "__main__":
    main()
