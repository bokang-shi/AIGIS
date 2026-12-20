"""Write only fresh checkpoints to an isolated private destination."""

from __future__ import annotations

import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def destination(path: Path, writer, *, progress=False):
    """Publish a closed file atomically. Only an in-progress optimiser state can rotate."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", delete=False) as f:
        tmp = Path(f.name)
    try:
        writer(tmp)
        if progress:
            os.replace(tmp, path)
        else:
            # Publishing a complete model must fail if another job already finished it.
            os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def partial(path):
    return path.with_name(path.name + ".optimizer.pt")


def resume_state(path, cfg, seed, net, optimizer, schedule, device):
    import torch

    ckpt = torch.load(partial(path), map_location=device, weights_only=True)
    if ckpt["cfg"] != cfg or ckpt["seed"] != seed:
        raise ValueError(f"Checkpoint identity changed for {path.name}.")
    net.load_state_dict(ckpt["weights"])
    optimizer.load_state_dict(ckpt["opt"])
    schedule.load_state_dict(ckpt["sch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(ckpt["rng"].cpu(), device)
    else:
        torch.set_rng_state(ckpt["rng"].cpu())
    return ckpt["epoch"], ckpt["history"]


def progress_state(path, cfg, seed, net, optimizer, schedule, device, history):
    import torch

    state = dict(
        cfg=cfg,
        seed=seed,
        epoch=history[-1]["epoch"],
        history=history,
        weights=net.state_dict(),
        opt=optimizer.state_dict(),
        sch=schedule.state_dict(),
        rng=torch.cuda.get_rng_state(device)
        if device.type == "cuda"
        else torch.get_rng_state(),
    )
    destination(partial(path), lambda f: torch.save(state, f), progress=True)


def finish(path, state):
    import torch

    destination(path, lambda f: torch.save(state, f))
    partial(path).unlink(missing_ok=True)
