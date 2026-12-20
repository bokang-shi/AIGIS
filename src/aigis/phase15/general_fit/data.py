"""Inputs for the fitted General parents. These arrays are private prerequisites."""

import os
from pathlib import Path

import numpy as np
import pandas as pd

from ..molecular.assets import Assets, read

SOURCES = ("cb", "expand")
PANEL = ("screens", "dm", "23")
HEADS = ("five", "balanced", "ppb")
TREES = ("list", "price", "activity", "seen")


class Bank(Assets):
    def __init__(self, root, rebuilt=None):
        super().__init__(root)
        self.legacy = self.outputs.parent.parent
        self.port = self.outputs / "portable"
        self.veto = self.expansion / "panel_transfer/source_veto.tsv.gz"
        self.input_port = (
            self.port if rebuilt is None else Path(rebuilt) / self.relative(self.port)
        )

    def bind(self):
        """The private feature kernels bind their immutable root when imported."""
        root = self.root.expanduser().resolve(strict=True)
        bound = (
            Path(os.environ.setdefault("AIGIS_ROOT", str(root)))
            .expanduser()
            .resolve(strict=True)
        )
        if bound != root:
            raise ValueError("Pass the same root as AIGIS_ROOT, or start a new process")
        from .._stack._location import PH13

        if PH13.resolve() != self.legacy.resolve():
            raise RuntimeError("A different training root is already bound")

    def records(self, dataset):
        if dataset not in (*PANEL, "calib"):
            raise ValueError("Unexpected General development partition")
        return self.legacy / f"banks/mask_{dataset}/records.tsv.gz"

    def data(self, dataset):
        return pd.read_table(self.records(dataset), na_filter=False)

    def features(self, dataset):
        if dataset not in ("calib", "screens", "dm", "23"):
            raise ValueError("Unknown gate partition")
        return read(self.outputs / f"local/{dataset}.npz", "five")["five"]

    def relative(self, path):
        return path.relative_to(self.root)


def inventory(root, *, rebuild=False):
    """All input files consumed by General fit, after the molecular experts."""
    b = Bank(root)
    yield b.catalogue
    yield b.veto
    yield b.legacy / "analogues/indices/B.npz"
    yield b.outputs / "local/B/matrix.npy"
    yield b.outputs / "local/B/shape.npz"
    if rebuild:
        yield b.expansion / "wide_views/biological.npz"
        for channel in ("C", "P21", "P23"):
            yield b.legacy / f"analogues/indices/{channel}.npz"
    for ds in ("calib", "screens", "dm", "23"):
        yield b.records(ds)
        if ds != "23" or rebuild:
            yield b.outputs / f"local/{ds}.npz"
        if rebuild:
            for channel in ("B", "C", "P21" if ds == "calib" else "P23"):
                yield b.legacy / f"analogues/hits/{channel}/{ds}.npz"
            continue
        for k in SOURCES:
            if ds != "23":
                yield b.port / f"{k}/{ds}/index.npz"
            if ds == "calib":
                yield b.port / f"{k}/{ds}/main.npy"
            else:
                yield b.port / f"select/{k}_{ds}.npz"


def partitions(ds, d):
    if ds == "dm":
        subset = d[d.structure_match & d.follow]
        dose = pd.to_numeric(subset.px, errors="coerce")
        if not np.isfinite(dose).all():
            raise ValueError("A structurally matched quantitative result is missing")
        yield "D", "quant", subset.assign(y=dose.ge(6.0))
    else:
        for (source, lane), rows in d.groupby(
            ["source" if ds == "screens" else "stage", "lane"]
        ):
            yield source, lane, rows


def destination(root, output):
    parent = Path(output).expanduser().resolve()
    if parent.is_relative_to(Path(root).resolve()):
        raise ValueError("Refits must be kept separate from the reference tree")
    return parent


def save(path, **data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_suffix(".partial")
    with tmp.open("xb") as stream:
        np.savez(stream, **data)
    tmp.rename(path)
