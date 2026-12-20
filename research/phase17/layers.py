"""Fit and persist downstream estimators, regenerating candidate-specific scores per split."""

import argparse
import json
from pathlib import Path

import numpy as np

from aigis.phase15.molecular.assets import sha256
from aigis.phase17.calibration import Calibrator, blend, labels, recipe, select
from research.phase17.nested import gather, votes


def load_development(development):
    with np.load(development, allow_pickle=False) as d:
        return d["fold"], d["records"]


def identity(fold, config, bank, source):
    root = Path(bank)
    tasks = [*votes(fold + 6), fold + 6]
    sample = {}
    for k in tasks:
        record = json.loads(
            (root / f"group{k}" / "identity.json").read_text(encoding="utf8")
        )
        if record["group"] != k or record["panel"] != source:
            raise ValueError("A different training panel was supplied")
        sample[str(k)] = record
    return {"fold": int(fold), "params": config, "inputs": sample}


def train_fold(bank, development, dest, fold, *, ablation="all", seed=4187, threads=3):
    """Fit all six heads only on out-of-fold scores for the other three groups."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    spec = dest / "settings.json"
    meta = identity(
        fold,
        {"ablation": ablation, "seed": seed, "version": 1},
        bank,
        sha256(development),
    )
    if spec.exists():
        if json.loads(spec.read_text(encoding="utf8")) != meta:
            raise ValueError("Stored downstream model has different inputs")
        if (dest / "columns.json").exists():
            return
    else:
        with spec.open("x", encoding="utf8") as h:
            json.dump(meta, h, indent=2, sort_keys=True)
    groups, record = load_development(development)
    q, panel = gather(bank, fold, groups)
    if len(q) != sum(groups != fold):
        raise ValueError("Incomplete inner predictions")
    y, w = labels(panel, record, q)
    print(
        "fitting",
        fold,
        ablation,
        len(q),
        int(panel.valid.sum()),
        int(y.sum()),
        int(w.sum()),
        flush=True,
    )
    learner = Calibrator.fit(panel, y, w, ablation=ablation, seed=seed, threads=threads)
    learner.save(dest)


def evaluation(bank, development, dest, fold, *, threads=2):
    """Return the score fields only. No evaluation labels are read into the models."""
    groups = np.load(development, allow_pickle=False)
    with groups as f:
        folds = f["fold"]
    q, slate = gather(bank, fold, folds, training=False)
    est = Calibrator.load(dest)
    return q, slate, est.score(slate, threads)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["bank", "development", "out"]:
        p.add_argument("--" + k, required=True, type=Path)
    p.add_argument("--fold", type=int, required=True, choices=range(4))
    p.add_argument("--seed", type=int, default=4187)
    p.add_argument(
        "--ablation",
        choices=["all", "witness", "molecule", "responses", "no_update"],
        default="all",
    )
    p.add_argument("--threads", type=int, default=4)
    p.add_argument(
        "--assets",
        type=Path,
        help="Supply the reference bank to apply the dose correction",
    )
    p.add_argument(
        "--policy",
        default="independent",
        choices=["adjusted", "relative", "wide", "independent", "strict", "anchor"],
    )
    a = p.parse_args()
    path = a.out / f"fold{a.fold}" / f"{a.ablation}_{a.seed}"
    train_fold(
        a.bank,
        a.development,
        path,
        a.fold,
        ablation=a.ablation,
        seed=a.seed,
        threads=a.threads,
    )
    q, slate, scores = evaluation(
        a.bank, a.development, path, a.fold, threads=a.threads
    )
    admit, priority = blend(slate, scores, *recipe(a.policy))
    ids, ix, rank = select(slate.ids, admit, priority)
    payload = {
        "query": q,
        "before": ids,
        "entry": np.take_along_axis(admit, ix, 1),
        "priority": rank,
    }
    if a.assets:
        from aigis.phase15.molecular.dose import order

        with np.load(a.development, allow_pickle=False) as panel:
            payload["top"] = order(
                a.assets,
                panel["packed"][q],
                ids,
                rank,
                cohort="23",
                variant="count",
                beta=4.5,
            )
    suffix = "dose" if a.assets else "basic"
    file = path / f"{a.policy}_{suffix}.npz"
    if file.exists():
        with np.load(file, allow_pickle=False) as prior:
            for name, v in payload.items():
                if not np.allclose(prior[name], v, atol=1.0e-6):
                    raise ValueError("Mismatched predictions on resumption")
    else:
        tmp = file.with_suffix(".part")
        with tmp.open("wb") as f:
            np.savez_compressed(f, **payload)
        tmp.rename(file)
    print(file.name, len(q), sha256(file), flush=True)


if __name__ == "__main__":
    main()
