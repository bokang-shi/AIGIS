"""Private PBS workflow for grouped refits, evidence ablations and receptor experiments.

Running plan is always a dry run. Only an explicit submit command invokes qsub.
Use the same work tree and run name to continue incomplete arrays.
"""

import argparse
import itertools
import json
import os
import re
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from aigis.phase17.rotation import ARMS, SEEDS, Allocation
from research.phase17.aggregate import write_once

VARIANTS = (
    "joint",
    "joint-iid",
    "joint-feedback",
    "joint-shared",
    "joint-latent",
    "joint-wide",
    "joint-assay",
    "joint-span",
)
SPLITS = ("prot0", "family1")
AUX = ("all", "no_update", "witness")
MAIN = {
    "pilot": (ARMS[:1], SEEDS[:1]),
    "views": (ARMS[:1], SEEDS),
    "factorial": (ARMS, SEEDS),
}
MAIN["ablate"] = (ARMS[:1], SEEDS)
MODES = (*MAIN, "induction", "programmes")


# Inputs are relative to $WORK except for the existing Phase XV resources tree.
def local_files(root):
    base = Path(root) / "phase17" / "input"
    return {
        "development": base / "development.npz",
        "graph_cache": base / "graph_cache",
        "measured": base / "measured.npy",
        "broad": base / "broad.npy",
        "descriptors": base / "protein.npz",
        "trials": {name: base / f"{name}.npz" for name in SPLITS},
        "historical": {
            "state": [base / f"{k}_1351.pt" for k in ("mode", "control")],
            "attention": [base / f"{k}_6523.pt" for k in ("views", "ablate")],
        },
    }


def molecular(mode):
    arms, seeds = MAIN[mode]
    out = []
    for i in range(1, 73):
        task = Allocation.task(i)
        if task.arm in arms and task.seed in seeds:
            out.append(i)
    return out


def families(mode):
    if mode == "ablate":
        return {v: ("views",) for v in ("views", "joint", "joint-iid")}
    if mode == "factorial":
        return {**{k: (k,) for k in ARMS}, "combined": ARMS}
    if mode in MAIN:
        return {"views": ("views",)}
    return {}


def source(root, mode, label):
    seed = MAIN[mode][1]
    models = local_files(root)["historical"]
    spec = {
        "historical": {k: [str(a) for a in v] for k, v in models.items()},
        "trained": {
            "adjust": [
                {
                    "seed": s,
                    "arm": k,
                    "folder": str(Path(root) / "phase17" / "molecular" / "full"),
                }
                for k, s in itertools.product(families(mode)[label], seed)
            ]
        },
    }
    if mode == "ablate" and label != "views":
        spec["descriptors"] = str(local_files(root)["descriptors"])
        spec["trained"]["programme"] = [
            {
                "seed": s,
                "arm": "views",
                "variant": label,
                "folder": str(Path(root) / "phase17" / "programme" / "full"),
            }
            for s in seed
        ]
    return spec


@dataclass(frozen=True)
class Stage:
    name: str
    jobs: tuple
    gpu: bool
    wall: str
    depends: tuple = ()
    memory: int = 48
    cores: int = 4

    def which(self, index):
        if not 1 <= index <= len(self.jobs):
            raise IndexError("Invalid one-based PBS array index")
        return self.jobs[index - 1]


def stages(mode):
    if mode == "induction":
        jobs = tuple(itertools.product(SPLITS, SEEDS, VARIANTS))
        return [
            Stage("inductive", jobs, True, "03:00:00", memory=64),
            Stage("collate", (0,), False, "00:20:00", ("inductive",), 8, 1),
        ]
    if mode == "programmes":
        return [
            Stage(
                "learn",
                tuple(itertools.product([1, 17, 33], VARIANTS)),
                True,
                "06:00:00",
                memory=64,
            )
        ]
    groups = list(families(mode))
    extra = []
    if mode == "ablate":
        extra = [
            Stage(
                "learn",
                tuple(itertools.product(molecular("views"), ["joint", "joint-iid"])),
                True,
                "06:00:00",
                memory=64,
            )
        ]
    return [
        *extra,
        Stage("refit", tuple(molecular(mode)), True, "04:00:00", memory=64),
        Stage("lookup", tuple(range(10)), False, "04:00:00", cores=4),
        Stage(
            "render",
            tuple(itertools.product(groups, range(10))),
            True,
            "02:00:00",
            ("refit", "lookup", *(j.name for j in extra)),
            64,
        ),
        Stage(
            "heads",
            tuple(itertools.product(groups, range(4), AUX)),
            False,
            "03:00:00",
            ("render",),
            48,
            6,
        ),
        Stage(
            "export",
            tuple(itertools.product(groups, range(4))),
            False,
            "00:45:00",
            ("heads",),
            24,
            2,
        ),
        Stage("metrics", tuple(groups), False, "00:20:00", ("heads",), 8, 1),
    ]


def command(root, mode, stage, index):
    """The same argv lists are used for dry runs and execution."""
    root = Path(root)
    p = local_files(root)
    home = root / "phase17"
    output = home / "output" / mode
    table = {s.name: s for s in stages(mode)}
    job = table[stage].which(index)
    cpu = table[stage].cores
    assets = os.environ.get("AIGIS_ROOT", str(root / "resources"))
    shared = ["--assets", assets]
    data = ["--development", p["development"]]
    common = [
        *shared,
        *data,
        "--graph-cache",
        p["graph_cache"],
        "--packed",
        p["measured"],
        p["broad"],
    ]
    extra = ["--descriptors", p["descriptors"]]
    free = ["--min-free-gib", os.getenv("AIGIS_FREE_GIB", "30")]
    if stage == "refit":
        return "aigis.phase17.refit", [
            *common,
            "--regime",
            "full",
            "--tasks",
            job,
            "--out",
            home / "molecular",
            *free,
        ]
    if stage == "lookup":
        args = [*shared, *data, "--folds", job, "--out", home / "lookup"]
        if os.environ.get("AIGIS_LOOKUP"):
            args += ["--native", os.environ["AIGIS_LOOKUP"]]
        return "research.phase17.historical", args
    if stage == "learn":
        task, variant = job
        return "research.phase17.train_panel", [
            *common,
            *extra,
            "--out",
            home / "programme",
            "--regime",
            "history" if mode == "programmes" else "full",
            "--tasks",
            task,
            "--variants",
            variant,
            *free,
        ]
    if stage == "inductive":
        split, seed, variant = job
        return "research.phase17.inductive", [
            *shared,
            *extra,
            "--trial",
            p["trials"][split],
            "--packed",
            p["measured"],
            "--out",
            output / split,
            "--seed",
            seed,
            "--variants",
            variant,
            *free,
        ]
    if stage == "collate":
        return "collect", []
    label = job if stage == "metrics" else job[0]
    run = output / label
    layers = run / "layers"
    config = output / (label + ".json")
    inputs = run / "candidates"
    if stage == "render":
        return "research.phase17.nested", [
            *shared,
            *data,
            "--models",
            config,
            "--lookups",
            home / "lookup",
            "--group",
            job[1],
            "--out",
            inputs,
            "--threads",
            cpu,
            *free,
        ]
    if stage == "heads":
        return "research.phase17.layers", [
            *shared,
            *data,
            "--bank",
            inputs,
            "--fold",
            job[1],
            "--ablation",
            job[2],
            "--out",
            layers,
            "--threads",
            cpu,
        ]
    if stage == "export":
        fold = f"fold{job[1]}"
        return "research.phase17.export", [
            *shared,
            "--panel",
            p["development"],
            "--sources",
            config,
            "--weights",
            layers / fold / "all_4187",
            "--folder",
            run / "models" / fold,
        ]
    if stage == "metrics":
        return "research.phase17.aggregate", [
            *data,
            "--out",
            run / "rankings.json",
            "--layers",
            layers,
            "--ablations",
            *AUX,
        ]
    raise ValueError(stage)


def collate(root):
    folder = Path(root) / "phase17" / "output" / "induction"
    values = []
    for split, seed, key in stages("induction")[0].jobs:
        file = folder / split / str(seed) / key / "evaluation.json"
        metrics = json.loads(file.read_text(encoding="utf8"))
        values.append(
            {"split": split, "seed": seed, "variant": key, "metrics": metrics}
        )
    write_once(folder / "summary.json", values)


def pbs(stage, mode, work, size, device, predecessors):
    env = ",".join(
        [f"WORK={work}", f"STAGE={stage.name}", f"CAMPAIGN={mode}"]
        + [
            k
            for k in (
                "AIGIS_SETUP",
                "AIGIS_SOURCE",
                "AIGIS_ROOT",
                "AIGIS_LOOKUP",
                "AIGIS_FREE_GIB",
                "AIGIS_NATIVE",
            )
            if os.getenv(k)
        ]
    )
    n = len(stage.jobs)
    if n == 0 or size < 1 or device not in ["L40S", "A100", "RTX6000", "any"]:
        raise ValueError("Check device, array size and concurrency")
    resources = f"select=1:ncpus={stage.cores}:mem={stage.memory}gb"
    if stage.gpu:
        resources += ":ngpus=1"
        if device != "any":
            resources += f":gpu_type={device}"
    args = [
        "qsub",
        "-N",
        "x17" + stage.name,
        "-l",
        resources,
        "-l",
        "walltime=" + stage.wall,
        "-v",
        env,
    ]
    if n > 1:
        args += ["-J", f"1-{n}%{min(n, size)}"]
    if predecessors:
        args += ["-W", "depend=afterok:" + ":".join(predecessors)]
    file = Path(__file__).resolve().parents[1] / "hpc" / "phase17.pbs"
    return args + [str(file)]


def launch(root, mode, do_submit, limit, device, start):
    root = Path(root).expanduser().resolve()
    if re.search(r"[,\r\n]", str(root)):
        raise ValueError("Incompatible PBS work path")
    queue = stages(mode)
    i0 = 0 if start is None else [w.name for w in queue].index(start)
    folder = root / "phase17" / "output" / mode
    jobs = {}
    if do_submit:
        os.umask(0o077)
        if not (root / "gpu/bin/python").is_file():
            raise FileNotFoundError("Activate a GPU environment at WORK/gpu")
        verify_resources(root, mode)
        folder.mkdir(parents=True, exist_ok=True)
        for name in families(mode):
            write_once(folder / (name + ".json"), source(root, mode, name))
    for s in queue[i0:]:
        args = pbs(
            s, mode, root, limit, device, [jobs[k] for k in s.depends if k in jobs]
        )
        print(shlex.join(args), flush=True)
        if do_submit:
            job = subprocess.check_output(args, cwd=folder, text=True).strip()
            if not re.fullmatch(r"\d+(\[\])?(\.[a-zA-Z0-9.\-_]+)?", job):
                raise ValueError(f"Unrecognised qsub response {job}")
            with (folder / "submissions.jsonl").open("a", encoding="utf8") as f:
                f.write(
                    json.dumps(
                        {
                            "job": job,
                            "stage": s.name,
                            "count": len(s.jobs),
                            "argv": args,
                        }
                    )
                    + "\n"
                )
            jobs[s.name] = job
            print(s.name, job, flush=True)
        else:
            jobs[s.name] = "<" + s.name + ">"


def verify_resources(root, mode):
    p = local_files(root)
    files = [p["measured"]]
    if mode == "induction":
        files.extend(p["trials"].values())
    else:
        files.extend(
            [
                p["graph_cache"] / "manifest.json",
                p["graph_cache"] / "w_graph.npy",
                p["development"],
                p["broad"],
            ]
        )
    if mode in MAIN:
        files.append(p["development"].with_name("historical_candidates.npz"))
        for group in p["historical"].values():
            files += group
    if mode not in MAIN or mode == "ablate":
        files.append(p["descriptors"])
    for path in files:
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("plan", "submit", "run", "show", "check"))
    p.add_argument("mode", choices=MODES)
    p.add_argument("--work", type=Path, default=os.environ.get("WORK"))
    p.add_argument("--stage")
    p.add_argument("--index", default=1, type=int)
    p.add_argument("--limit", default=4, type=int)
    p.add_argument("--gpu", choices=["L40S", "A100", "RTX6000", "any"], default="L40S")
    a = p.parse_args()
    if a.work is None:
        p.error("Supply --work or WORK")
    root = a.work.expanduser().resolve()
    if a.action == "check":
        verify_resources(root, a.mode)
        print("Ready for", a.mode)
    elif a.action in ("run", "show"):
        if a.stage is None:
            p.error("Supply --stage")
        module, argv = command(root, a.mode, a.stage, a.index)
        if module == "collect":
            if a.action == "run":
                collate(root)
            else:
                print("Collect all recipient evaluations")
            return
        args = [sys.executable, "-B", "-u", "-m", module, *map(str, argv)]
        print(shlex.join(args), flush=True)
        if a.action == "run":
            os.umask(0o077)
            subprocess.run(args, check=True)
    else:
        launch(root, a.mode, a.action == "submit", a.limit, a.gpu, a.stage)


if __name__ == "__main__":
    main()
