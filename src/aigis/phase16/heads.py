"""Query and series post-processing with versioned private heads supplied by the caller."""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from .evidence import (
    LOCAL,
    RELATIONS,
    corrections,
    individual_design,
    predict_locals,
    series_design,
)
from .series import TARGETS, SeriesKernel, donor, neighbours, pair_table


def read_graphs(path):
    with np.load(path, allow_pickle=False) as data:
        support = data["support"]
        graphs = {}
        for name in ("struct", "function"):
            values = tuple(data[f"{name}_{k}"] for k in ("data", "indices", "indptr"))
            graph = csr_matrix(values, shape=(TARGETS, TARGETS))
            graph.check_format(full_check=True)
            graph = graph.maximum(graph.T)
            graph.setdiag(0)
            graph.eliminate_zeros()
            graphs[name] = graph.tocsr()
        if support.shape != (TARGETS,) or (support < 0).any():
            raise ValueError("Invalid protein support counts")
    return support, graphs


def pool_output(ids, values):
    """Choose ten candidates by entry first, then order them by priority."""
    if (
        values.shape != (*ids.shape, 2)
        or ids.ndim != 2
        or not len(ids)
        or (ids >= 0).sum(1).min() < 10
        or not np.isfinite(values).all()
    ):
        raise ValueError("Invalid candidate array or fewer than ten targets")
    select = np.argsort(
        -np.where(ids >= 0, values[..., 0], -np.inf), axis=1, kind="stable"
    )[:, :10]
    order = np.take_along_axis(values[..., 1], select, axis=1)
    idx = np.take_along_axis(select, np.argsort(-order, axis=1, kind="stable"), axis=1)
    before = np.take_along_axis(ids, idx, axis=1)
    if (np.diff(np.sort(before, axis=1), axis=1) == 0).any():
        raise ValueError("Repeated nominee")
    return before, np.take_along_axis(values, idx[..., None], axis=1)


def write_heads(output, *, evidence, local, relations, policies):
    """Assemble only fitted model resources in a new private directory.

    The protein evidence source can be a Phase XV witness history. The resulting
    graph file excludes measured query outcomes, historical structures and predictions.
    """
    output = Path(output)
    output.mkdir(exist_ok=False, parents=True)
    requested = ["support"] + [
        f"{name}_{field}"
        for name in ("struct", "function")
        for field in ("data", "indices", "indptr")
    ]
    with np.load(evidence, allow_pickle=False) as f:
        np.savez(output / "graphs.npz", **{key: f[key] for key in requested})
    for prefix, inputs, kinds in [
        ("receiver", local, LOCAL),
        ("edge", relations, RELATIONS),
    ]:
        for kind in kinds:
            (output / f"{prefix}_{kind}.lgb").write_bytes(
                Path(inputs[kind]).read_bytes()
            )
    hashes = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(output.iterdir())
    }
    cfg = {
        name: {
            "coeff": np.asarray(policies[name]["coeff"], dtype=float).tolist(),
            "dose": float(policies[name]["dose"]),
        }
        for name in ("single", "series")
    }
    manifest = {"format": 1, "coefficients": cfg, "sha256": hashes}
    (output / "heads.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


class EvidenceModel:
    def __init__(self, directory, native, *, threads=2):
        import lightgbm as lgb

        directory = Path(directory)
        plan = json.loads((directory / "heads.json").read_text(encoding="utf-8"))
        if plan["format"] != 1:
            raise ValueError("Unknown Phase XVI head format")

        def source(key):
            path = directory / key
            if hashlib.sha256(path.read_bytes()).hexdigest() != plan["sha256"].get(key):
                raise ValueError(f"Damaged head file {key}")
            return path

        self.weights = {}
        self.dose = {}
        self.threads = threads
        for key in ("single", "series"):
            c = plan["coefficients"][key]
            u = np.asarray(c["coeff"], "f")
            beta = float(c["dose"])
            if (
                u.shape != (2, 32)
                or not np.isfinite(u).all()
                or beta < 0
                or not np.isfinite(beta)
            ):
                raise ValueError(f"Invalid {key} parameters")
            self.weights[key] = u
            self.dose[key] = beta
        self.support, self.graphs = read_graphs(source("graphs.npz"))
        self.kernel = SeriesKernel(native, threads)

        def read(prefix, kinds):
            return {
                k: lgb.Booster(model_file=str(source(f"{prefix}_{k}.lgb")))
                for k in kinds
            }

        self.local = read("receiver", LOCAL)
        self.edges = read("edge", RELATIONS)

    def scores(
        self, features, packed, hidden, *, series, device="cuda", chunk_size=2048
    ):
        """Yield blocks after constructing the graph over the complete query set."""
        ids = features["ids"]
        n = len(ids)
        if (
            chunk_size < 1
            or ids.shape != (n, 32)
            or n < 1
            or ids.min() < 0
            or ids.max() >= TARGETS
            or (np.diff(np.sort(ids, axis=1), axis=1) == 0).any()
        ):
            raise ValueError("Need 32 unique, in-catalogue nominees per query")
        if series:
            graph = neighbours(packed, hidden, device=device)
            table = pair_table(features, packed, graph)
            refs = donor(ids, np.stack((features["prior"], features["initial"]), -1))
        for i in range(0, n, chunk_size):
            stop = min(i + chunk_size, n)
            sl = slice(i, stop)
            z = {k: v[sl] for k, v in features.items()}
            delta = corrections(
                z, predict_locals(z, self.support, self.local, self.threads)
            )
            if series:
                view = tuple(v[sl] for v in graph)
                X = self.kernel.pairs(table, i, stop).reshape(-1, 52)
                probs = {
                    key: tree.predict(X, num_threads=self.threads)
                    .astype("f")
                    .reshape(view[0].shape)
                    for key, tree in self.edges.items()
                }
                aug, _, _ = self.kernel.propose(z["ids"], refs, view)
                design = series_design(
                    z, aug, refs, view, probs, delta, self.graphs, self.kernel
                )
                score = np.einsum("ijc,rc->ijr", design, self.weights["series"])
                peer = view[0][:, 0] >= 0
            else:
                peer = np.zeros(stop - i, dtype=bool)
                aug = z["ids"]
                score = np.empty((*aug.shape, 2), "f")
            # A sole query and a batch of exact duplicates have no distinct neighbours.
            if not peer.all():
                individual = individual_design(z, self.support, delta)
                score[~peer, :32] = np.einsum(
                    "ijc,rc->ijr", individual[~peer], self.weights["single"]
                )
            yield sl, aug, score, peer
