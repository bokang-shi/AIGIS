"""Retrieve historical witnesses without touching the calibration or evaluation labels."""

import argparse
from pathlib import Path

import numpy as np

from aigis.phase15.witness.history import History, default_location
from aigis.phase15.witness.retrieval import Neighbors, search
from aigis.phase17.rotation import Allocation


def original(root, development, *, archive=True):
    candidate = Path(development).with_name("historical_candidates.npz")
    if archive and candidate.is_file():
        from research.phase17.freeze import unpack

        return unpack(candidate, development)

    from research.witness.development import load

    anchor = default_location(root).parent / "development_anchor.npz"
    if not anchor.is_file():
        raise FileNotFoundError("Supply the previous pre-pair anchor")
    h = History.load(default_location(root) / "history.npz")
    batch, _, _ = load(root, history=h, anchor=anchor)
    with np.load(development, allow_pickle=False) as z:
        n = len(z["fold"])
        if not np.array_equal(batch.fold[:n], z["fold"]) or not np.array_equal(
            batch.fp[:n], z["packed"]
        ):
            raise ValueError("Different development ligand ordering")
        if len(
            np.unique(np.column_stack([batch.group[:n], z["group"]]), axis=0)
        ) != len(np.unique(z["group"])):
            raise ValueError("Inconsistent development groups")
    return batch.take(np.arange(n)), h


def cohort(sources, h, job):
    train, stack, held = job.roles(sources.fold)
    query = np.r_[stack, held]
    src = sources.take(train)
    source = History.build(
        src, h.pos[train], h.neg[train], h.eligible, h.support, h.graphs
    )
    recipient = sources.take(query)
    if np.intersect1d(src.group, recipient.group).size:
        raise ValueError("A molecule group entered two roles")
    return source, recipient, train, query, len(stack)


def partition(sources, h, k):
    """Six pairs are sufficient to train 3-fold inner models for every outer group."""
    if k in range(6):
        return cohort(sources, h, Allocation.by_pair(k))
    if k not in range(6, 10):
        raise ValueError("Expected a pair 0..5 or evaluation group 6..9")
    test = k - 6
    train = np.flatnonzero(sources.fold != test)
    query = np.flatnonzero(sources.fold == test)
    src = History.build(
        sources.take(train), h.pos[train], h.neg[train], h.eligible, h.support, h.graphs
    )
    test_batch = sources.take(query)
    if np.intersect1d(sources.group[train], sources.group[query]).size:
        raise ValueError("A molecule group entered both reference and query")
    return src, test_batch, train, query, 0


def load_search(path, train, query):
    with np.load(path, allow_pickle=False) as z:
        if not np.array_equal(z["train"], train) or not np.array_equal(
            z["query"], query
        ):
            raise ValueError("Witness search belongs to another split")
        return tuple(Neighbors(z[f"id{i}"], z[f"fp{i}"], z[f"mv{i}"]) for i in range(2))


def build(root, development, out, native=None, folds=range(4)):
    from research.witness.development import native_search

    sources, h = original(root, development)
    handle = native_search(native) if native else None
    Path(out).mkdir(parents=True, exist_ok=True)
    for k in folds:
        source, recipient, train, query, number = partition(sources, h, k)
        path = Path(out) / f"lookup_f{k}.npz"
        if path.exists():
            load_search(path, train, query)
            continue
        print("search", k, len(source), len(query), number, flush=True)
        banks = search(recipient, source, accelerator=handle)
        payload = {"train": train, "query": query}
        for i, bank in enumerate(banks):
            if (
                bank.ids.min() < 0
                or bank.ids.max() >= len(source)
                or np.any(bank.morgan >= 1.0)
            ):
                raise ValueError("Check donor identities")
            if not np.isfinite(bank.views).all():
                raise ArithmeticError("Unusable neighbour evidence")
            payload.update(
                {f"id{i}": bank.ids, f"fp{i}": bank.morgan, f"mv{i}": bank.views}
            )
        tmp = path.with_suffix(".working")
        with tmp.open("wb") as f:
            np.savez_compressed(f, **payload)
        tmp.rename(path)
        print("ready", path.name, path.stat().st_size, flush=True)
    print("complete")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", required=True, type=Path)
    p.add_argument("--development", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--native", type=Path)
    p.add_argument("--folds", nargs="+", type=int, choices=range(10), default=range(4))
    a = p.parse_args()
    build(a.assets, a.development, a.out, a.native, a.folds)
