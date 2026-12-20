"""Train or verify the selected Broad branch against a private fitted lock."""

from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path

from ._inputs import STAGES, bind, folder, inventory, read_lock
from ._state import partial


KEYS = {"heads": "nets", "trees": "models", "lists": "sets"}


def selection(lock, stage, only):
    selected = {
        group: [s for s in lock[key] if not only or s in only]
        for group, key in KEYS.items()
        if stage in (group, "all")
    }
    missing = set(only) - {stem for values in selected.values() for stem in values}
    if missing:
        raise ValueError(
            f"Model identifiers outside this lock or stage: {sorted(missing)}"
        )
    return {k: v for k, v in selected.items() if v}


def model_path(output, stage, stem, era):
    w = folder(output)
    if stage == "heads":
        return w / "models" / era / stem / "model.pt"
    if stage == "trees":
        return w / "ranker" / "v2" / f"model_{stem}.lgb"
    if stage == "lists":
        return w / "sets" / f"{stem}.pt"
    raise ValueError(stage)


def run_stage(args, root, lock, stage, members, output):
    if stage == "trees":
        from . import _trees as module
    elif stage == "heads":
        from . import _heads as module
    else:
        from . import _lists as module

    bank = None
    for stem in members:
        path = model_path(output, stage, stem, args.era)
        if args.verify or (args.resume and path.is_file()):
            if stage == "trees":
                module.verify(root, lock, path, stem, args.threads)
            elif stage == "heads":
                module.verify(path, stem)
            else:
                module.verify(root, lock, path, stem)
            print("verified", stem, flush=True)
            continue
        print("probe" if args.probe else "training", stem, flush=True)
        if stage == "trees":
            value = module.train(
                root, lock, path, stem, 1 if args.probe else args.threads, args.probe
            )
        else:
            import torch

            if bank is None:
                device = torch.device("cpu" if args.probe else "cuda")
                data = args.era if stage == "heads" else lock
                bank = module.prepare(root, data, device, args.probe)
            value = module.train(path, stem, bank, args.probe)
        if args.probe:
            print(
                stem,
                "probe trees" if stage == "trees" else "probe loss",
                value,
                flush=True,
            )
        else:
            print("saved", path.relative_to(output), flush=True)
        gc.collect()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=os.environ.get("AIGIS_ROOT"),
        help="Immutable input root for the Broad archive.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Private, separate output root. Mirrors the model subdirectories.",
    )
    parser.add_argument("--stage", choices=STAGES, default="all")
    parser.add_argument(
        "--only",
        action="append",
        default=[],
        metavar="STEM",
        help="Select one exact member identifier. Repeat for more members.",
    )
    parser.add_argument(
        "--era",
        choices=("all", "early"),
        default="all",
        help="Reference split for the six molecular heads only.",
    )
    parser.add_argument(
        "--threads", type=int, help="Override each tree job's archived thread count."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--probe", action="store_true", help="Small CPU updates, no files written."
    )
    mode.add_argument(
        "--verify",
        action="store_true",
        help="Verify trained files from output or root.",
    )
    mode.add_argument(
        "--resume", action="store_true", help="Continue interrupted private training."
    )
    mode.add_argument(
        "--inventory", action="store_true", help="List required input paths, then exit."
    )
    args = parser.parse_args(argv)
    if args.root is None:
        parser.error("Supply --root or set AIGIS_ROOT.")
    if args.threads is not None and args.threads < 1:
        parser.error("--threads must be positive.")
    if args.era != "all" and args.stage != "heads":
        parser.error("--era early requires --stage heads.")
    if args.inventory:
        for path in inventory(args.root, args.stage, args.era):
            print(path.relative_to(args.root).as_posix())
        return
    root = bind(args.root)
    output = args.output.expanduser().resolve() if args.output is not None else root
    lock = read_lock(root)
    groups = selection(lock, args.stage, args.only)
    fitting = not (args.verify or args.probe)
    if fitting:
        if root == output or root in output.parents or output in root.parents:
            parser.error("Supply a distinct --output outside the immutable input tree.")
        for stage, members in groups.items():
            for stem in members:
                path = model_path(output, stage, stem, args.era)
                if not args.resume and (path.exists() or partial(path).exists()):
                    raise FileExistsError(
                        f"Use --resume or a fresh destination for {stem}."
                    )
    if "heads" in groups or "lists" in groups:
        import torch

        torch.set_num_threads(1)
        if fitting:
            if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
                raise RuntimeError(
                    "Full neural fits require CUDA and bfloat16. For CPU tests use --probe."
                )
            torch.backends.cuda.matmul.allow_tf32 = True
    for stage, members in groups.items():
        run_stage(args, root, lock, stage, members, output)
        gc.collect()


if __name__ == "__main__":
    main()
