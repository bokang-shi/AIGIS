"""Refit the selected General stack on prepared development features or fresh head outputs."""

import argparse
import gc
import json
from pathlib import Path

from threadpoolctl import threadpool_limits

from .data import HEADS, PANEL, SOURCES, TREES, Bank, destination, save

STEPS = (
    "direct",
    "candidates",
    "aux",
    "gate",
    "trees",
    "corrections",
    "features",
    "policy",
)


def direct(bank, out, device):
    from ..molecular.direct_fit import SEEDS, checkpoint, fit

    for head in ("cb", "expanded", "fastdecision", "early", "earlier_fastdecision"):
        for seed in SEEDS:
            d = checkpoint(out, head, seed).parent
            d.mkdir(parents=True, exist_ok=False)
            fit(bank.root, d, head, seed, device)
            gc.collect()


def candidates(bank, out, device):
    from .rebuild import bank_rows

    for k in SOURCES:
        for ds in ("calib", *PANEL):
            bank_rows(bank, out, k, ds, device)
            gc.collect()


def aux(bank, out, device):
    from .broad import train

    for h in HEADS:
        train(bank, out, h, device)
        gc.collect()


def gate(bank, out):
    from .gate import train

    for hold in ("S", "N", "T", "D", "all"):
        save(
            out / bank.relative(bank.legacy) / f"regime/combined/{hold}.npz",
            **train(bank, hold),
        )


def trees(bank, out):
    from .trees import train

    for k in SOURCES:
        for head in TREES:
            train(bank, out, k, head)
            gc.collect()


def corrections(bank, out):
    from .corrections import train

    for k in SOURCES:
        for axis in ("global", "full"):
            save(
                out / bank.relative(bank.port) / f"correction/{k}_{axis}.npz",
                **train(bank, k, axis),
            )
            gc.collect()


def features(bank, out, device):
    from .rebuild import selector_rows

    for source in SOURCES:
        for ds in PANEL:
            selector_rows(bank, out, source, ds, device)
            gc.collect()


def policy(bank, out):
    from .policy import COMP, run, winners

    folder = out / "phase15_promotion_2026-12-20"
    folder.mkdir(exist_ok=True, parents=True)
    info = dict(
        primary="aigis_expand",
        reference="aigis_cb",
        policy="rank",
        nominated=96,
        macro_policy="MAP10 + 0.07 Hit1 + 0.12 measured preference, averaged across screens and publications",
        prechosen={},
        component=COMP,
    )
    for k in SOURCES:
        metrics, weights = run(bank, k)
        metrics.to_csv(folder / f"port_policy_{k}.tsv", sep="\t", index=False, mode="x")
        save(
            out / bank.relative(bank.port) / f"select/{k}_choices.npz",
            weights=weights,
            fields=COMP,
        )
        info["prechosen"].update(winners(k, metrics, weights))
    with (folder / "locked_portable.json").open("x", encoding="utf8") as stream:
        json.dump(info, stream, indent=2, allow_nan=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path, help="Separate output root for new files")
    parser.add_argument("stage", choices=[*STEPS, "all"])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Use new upstream fits to build candidate and selector inputs in the separate output root",
    )
    args = parser.parse_args()
    if args.stage in ("candidates", "features") and not args.rebuild:
        parser.error(
            "Explicit --rebuild is required to regenerate the development banks"
        )
    out = destination(args.root, args.out)
    bank = Bank(args.root, out if args.rebuild else None)
    bank.bind()
    if args.stage == "all":
        stages = (
            STEPS
            if args.rebuild
            else ("direct", "aux", "gate", "trees", "corrections", "policy")
        )
    else:
        stages = [args.stage]
    with threadpool_limits(1):
        for step in stages:
            print(step, flush=True)
            if step in ("direct", "aux", "candidates", "features"):
                import torch

                fn = {
                    "direct": direct,
                    "aux": aux,
                    "candidates": candidates,
                    "features": features,
                }[step]
                d = torch.device(args.device)
                if d.type == "cuda":
                    with torch.cuda.device(d):
                        fn(bank, out, d)
                else:
                    fn(bank, out, d)
            else:
                fn = {
                    "gate": gate,
                    "trees": trees,
                    "corrections": corrections,
                    "policy": policy,
                }[step]
                fn(bank, out)
            gc.collect()


if __name__ == "__main__":
    main()
