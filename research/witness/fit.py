"""Fit a new specific_witness stack from historical development data only."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from aigis.phase15.witness.history import History
from aigis.phase15.witness.policy import development_policy
from aigis.phase15.witness.retrieval import search
from aigis.phase15.witness.trees import tree_files
from development import frozen, load, native_search


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, values):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(values, stream, indent=2)
        stream.write("\n")


def publish_spec(root, folder):
    """Bind the new fit to the unmodified full-development policy and private inputs."""
    import torch

    with (folder / "boosters.json").open(encoding="utf-8") as stream:
        details = json.load(stream)
    model = torch.load(folder / "donor.pt", map_location="cpu", weights_only=True)
    if model["j"] != 4 or model["c"]["arm"] != "donor" or model["mode"] != "full":
        raise ValueError("The full donor fit is required")
    files = [folder / "history.npz", folder / "donor.pt", folder / "boosters.json"]
    files.extend(p for _, p in tree_files(folder))
    policy = development_policy(frozen(root) / "support")
    bank = History.load(folder / "history.npz")
    spec = dict(
        version=1,
        name="specific_witness",
        selector="pure_global",
        policy=policy,
        training_queries=len(bank),
        training_banks=np.bincount(bank.bank).tolist(),
        estimator="Full development fit. Independent performance unevaluated.",
        source_folds=np.bincount(bank.fold).tolist(),
        candidates=details["n_rows"],
        positive=details["n_active"],
        weak=details["n_weak"],
        donor_seed=model["seed"],
        donor_config=model["c"],
        training_loss=model["loss"],
        dose=dict(variant="count", beta=5.0, cohort="23"),
        numpy=np.__version__,
        torch=str(torch.__version__),
        sha256={p.name: digest(p) for p in files},
    )
    if spec["training_banks"] != [18324, 3532] or spec["candidates"] != 978350:
        raise ValueError("Unexpected training rows. Use pinned feature dependencies.")
    write_json(folder / "model.json", spec)


def train(root, folder, *, accelerator=None, device="cuda", threads=1):
    """Resume only existing partial resources from this same training run."""
    from train_trees import fit as fit_trees, training_table

    if (folder / "model.json").exists():
        raise FileExistsError("A full fit already exists. Choose a fresh --directory.")
    folder.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    history_path = folder / "history.npz"
    history = History.load(history_path) if history_path.exists() else None
    batch, donors, source = load(root, history=history)
    if history is None:
        donors.save(history_path)
    nb = search(batch, donors, accelerator=accelerator)
    with np.load(frozen(root) / "support/neighbours.npz") as reference:
        for key in ("ids", "views", "morgan"):
            np.testing.assert_array_equal(getattr(nb[0], key), reference[key])
    print("donors", len(donors), "time", round(time.monotonic() - start, 1), flush=True)
    if not (folder / "boosters.json").exists():
        table = training_table(batch, donors, source, nb)
        report = fit_trees(table, folder, threads=threads)
        report.update(
            n_rows=len(table.query),
            n_active=int(table.active.sum()),
            n_weak=int(table.weak.sum()),
        )
        write_json(folder / "boosters.json", report)
        del table
    if not (folder / "donor.pt").exists():
        import torch
        from train_reader import fit as fit_reader, tensors

        torch.set_float32_matmul_precision("high")
        torch.set_num_threads(threads)
        data = tensors(batch, donors, source, nb, device)
        fit_reader(data, folder)
        del data
    publish_spec(root, folder)
    print("complete", round(time.monotonic() - start, 1), "seconds", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--native", type=Path, help="Locally compiled nearest.cpp")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    directory = args.directory.resolve()
    root = args.root.resolve(strict=True)
    if directory.is_relative_to(root) or root.is_relative_to(directory):
        parser.error("Fit into a new private directory outside the immutable inputs")
    fn = native_search(args.native) if args.native else None
    train(
        args.root, directory, device=args.device, threads=args.threads, accelerator=fn
    )


if __name__ == "__main__":
    main()
