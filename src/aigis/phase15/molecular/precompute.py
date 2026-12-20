"""Optional one-off W graph extraction for a private CPU or GPU node."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from .assets import Assets, read, sha256
from .encoders import GRAPH_SHA256, graph_block, load_graph, matmul

BLOCK = 2048
NAME = "w_graph.npy"


def _source(assets):
    index = assets.w_graph / "observations.npz"
    size = len(read(index, "raw")["raw"])
    if size != 743295:
        raise ValueError("Wrong W ligand registry")
    return dict(
        kind="CheMeleon layer 6",
        encoder=GRAPH_SHA256,
        order=sha256(index),
        rows=size,
        width=2048,
        dtype="<f4",
    )


def open_cache(assets, directory):
    """Authenticate the raw matrix against the completed export and the current W index."""
    directory = Path(directory)
    meta = json.loads((directory / "manifest.json").read_text())
    if meta["source"] != _source(assets):
        raise ValueError("W cache and ligand registry do not match")
    path = directory / NAME
    if sha256(path) != meta["sha256"]:
        raise ValueError("W graph cache checksum mismatch")
    arr = np.load(path, allow_pickle=False, mmap_mode="r")
    if arr.shape != (meta["source"]["rows"], 2048) or arr.dtype != np.dtype("<f4"):
        raise ValueError("Wrong W graph matrix shape or precision")
    return arr


def _write(directory, name, payload):
    tmp = directory / (name + ".writing")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf8")
    tmp.replace(directory / name)


@torch.inference_mode()
def build(root, directory, *, device="cpu", resume=False):
    """Write one lossless float32 cache, in original order. Refuse any completed destination."""
    assets = Assets(root)
    directory = Path(directory).resolve()
    source = _source(assets)
    n = source["rows"]
    shape = n, source["width"]
    if (directory / "manifest.json").exists():
        raise FileExistsError("Completed cache already exists")
    if resume:
        checkpoint = json.loads((directory / "progress.json").read_text())
        if checkpoint["source"] != source:
            raise ValueError("W inputs changed since the checkpoint")
        graph = np.load(directory / NAME, mmap_mode="r+", allow_pickle=False)
        if graph.shape != shape or graph.dtype != np.dtype("<f4"):
            raise ValueError("Cannot resume an incompatible W graph cache")
        start = checkpoint["next"]
    else:
        directory.mkdir(exist_ok=False, parents=True)
        if shutil.disk_usage(directory).free < n * 2048 * 4 + 256 * 2**20:
            raise OSError("Allow 6.4 GB free for the W graph matrix")
        graph = np.lib.format.open_memmap(
            directory / NAME, mode="w+", dtype="<f4", shape=shape
        )
        start = 0
        _write(directory, "progress.json", dict(next=0, source=source))
    weights = load_graph(assets, device)
    with matmul("highest"):
        for i in range(start, n, BLOCK):
            end = min(i + BLOCK, n)
            path = assets.w_graph / f"{i:06d}.npz"
            np.testing.assert_array_equal(read(path, "pos")["pos"], np.arange(i, end))
            for rows, z in graph_block(path, np.arange(end - i), weights):
                graph[i + rows] = z.cpu().numpy()
            if not np.isfinite(graph[i:end]).all():
                raise ValueError(f"Non-finite W activations at {i}")
            graph.flush()
            _write(directory, "progress.json", dict(next=end, source=source))
            print(end, n, flush=True)
    del graph
    _write(
        directory, "manifest.json", dict(source=source, sha256=sha256(directory / NAME))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    build(args.root, args.cache, device=args.device, resume=args.resume)
