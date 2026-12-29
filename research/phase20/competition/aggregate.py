"""Build aggregate-only tables from the six archived development comparisons."""
from pathlib import Path
from collections import Counter
import argparse
import csv
import hashlib
import json
import math
import re

HERE = Path(__file__).resolve().parent
EXPERIMENTS = {
    "history_sets": ("binding", "bio", "drug", "protein"),
    "history_repeat": ("drug", "protein"),
}
SIZES = dict(binding=13289, bio=5497, drug=5593, protein=5340)
ARMS = ("relation", "direct", "exposure", "reassigned", "signs", "drug_edges", "target_edges")
BASE = ("ConPLex", "Komet", "AIGIS")
ALLOWED = {*BASE, *ARMS, *("with_" + k for k in ARMS)}
METRICS = ("auc", "ap", "precision", "recall", "mcc")
KEY = re.compile(r"[A-Za-z0-9_]+")
FAMILIES = {"history_sets": [140237, 286513, 731737],
            "history_repeat": [411341, 520577, 770473, 868663, 954851]}


def require(ok):
    if not ok:
        raise ValueError("Inconsistent comparison record")


def sha(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    with path.open(encoding="utf8", newline="") as src:
        yield from csv.DictReader(src, delimiter="\t")


def write(path, values):
    with path.open("x", encoding="utf8", newline="\n") as stream:
        out = csv.DictWriter(stream, list(values[0]), delimiter="\t", lineterminator="\n")
        out.writeheader()
        out.writerows(values)


def check(path, keys):
    stamp = path / "signed.json"
    hashes = read(stamp)
    require(set(hashes) == set(keys.split()))
    for filename, value in hashes.items():
        require(sha(path / filename) == value)
    return sha(stamp)


def tables(root, dest):
    performance, effects, cost, uncertainty, resampled = [], [], [], [], []
    ledger, fits = {}, {}
    for study, tasks in EXPERIMENTS.items():
        seeds = FAMILIES[study]
        for tag in tasks:
            p = root / study / "review" / tag
            origin = check(p, "review.json metrics.tsv effects.tsv locked.json")
            audit, lock = read(p / "review.json"), read(p / "locked.json")
            require(audit["protocol"] == sha(HERE / "history_read20.py"))
            require(audit["locked"] == sha(p / "locked.json"))
            require(lock["tag"] == tag and not lock["seen_public_labels"])
            require(lock["source"] == audit["protocol"])
            require(len(lock["cards"]) == len(seeds) * len(ARMS))
            for name, signature in lock["cards"].items():
                require(name in {f"{arm}_{seed}" for seed in seeds for arm in ARMS})
                path = root / study / tag / name
                require(signature == sha(path / "card.json"))
                card = read(path / "card.json")
                plan = card["plan"]
                record = plan["meta"]
                require(name == f"{plan['arm']}_{plan['seed']}" and record["tag"] == tag)
                require(record["epochs"] == len(card["train_losses"]) == 26 and record["seeds"] == seeds)
                require(record["protocol"] == sha(HERE / "HISTORY_SETS.md"))
                require(record["source"] == sha(HERE / "history_sets20.py") and record["k"] == 64)
                if study == "history_repeat":
                    require(record["replicate_driver"] == sha(HERE / "history_repeat20.py"))
                require(not card["outcomes"] and card["drift"] < .002)
                for key, f in [("weights", "model.pt"), ("predictions", "forecast.npy")]:
                    require(sha(path / f) == card[key])
                fits[f"{study}/{tag}/{name}"] = {k: card[k] for k in ("weights", "predictions")}
                fits[f"{study}/{tag}/{name}"].update(card=signature, neighbours=record["neighbours"])
            id_ = study + "/" + tag
            ledger[id_] = dict(review=origin, predictions=lock["predictions"], models=len(lock["cards"]),
                               input=lock["axes"]["outputs/cp/" + tag + ".npz"],
                               public_evaluation=audit["reviewed_public_file"], validation=lock["thresholds"])
            for row in lines(p / "metrics.tsv"):
                if row["method"] not in ALLOWED or row["rule"] not in {"archive", "F05", "F1", "F2"}:
                    continue
                require(row["tag"] == tag and int(row["n"]) == SIZES[tag])
                require(float(row["predicted"]) == float(row["tp"]) + float(row["fp"]))
                require(float(row["truth"]) == float(row["tp"]) + float(row["fn"]))
                require(all(math.isfinite(float(row[k])) for k in METRICS))
                cols = ("method", "rule", "n", "truth", "drugs", "proteins", "predicted", "tp", "fp", "fn", *METRICS)
                performance.append(dict(study=study, cohort=tag, **{k: row[k] for k in cols}))
            for row in lines(p / "effects.tsv"):
                if row["method"] not in ALLOWED or row["rule"] != "archive":
                    continue
                if row["base"] not in {"AIGIS", "Komet", "ConPLex", "direct", "reassigned", "with_direct"}:
                    continue
                require(row["metric"] in METRICS and float(row["lo"]) <= float(row["delta"]) <= float(row["hi"]))
                cols = ("method", "base", "metric", "delta", "lo", "hi")
                effects.append(dict(study=study, cohort=tag, **{k: row[k] for k in cols}))
            if tag not in ("protein", "drug"):
                continue
            if study == "history_sets":
                sub = root / study / "resampled" / tag
                ledger[id_]["sensitivity"] = check(sub, "record.json budgets.tsv paired.tsv thresholds.tsv")
                meta = read(sub / "record.json")
                require(meta["parent"] == origin and meta["code"] == sha(HERE / "operating20.py"))
                require(meta["design"] == sha(HERE / "OPERATING.md"))
                for x in lines(sub / "paired.tsv"):
                    if x["metric"] not in {"precision", "recall"}:
                        continue
                    require(x["method"] in ALLOWED and x["reference"] in BASE and x["tag"] == tag)
                    require(x["groups"] in {"drug", "protein", "product"} and x["scope"] in {"joint", "validation"})
                    cols = ("tag", "groups", "scope", "replicates", "method", "reference",
                            "joint_win", "metric", "positive", "lo", "median", "hi")
                    resampled.append({k: x[k] for k in cols})
            else:
                sub = root / study / "equal_work" / tag
                ledger[id_]["equal_work"] = check(sub, "protocol.json estimates.tsv paired.tsv")
                meta = read(sub / "protocol.json")
                require(meta["parent"] == origin and meta["source"] == sha(HERE / "equal_work20.py"))
                require(meta["study"] == sha(HERE / "BUDGETS.md") and meta["draws"] == 2048)
                for x in lines(sub / "estimates.tsv"):
                    require(x["method"] in ALLOWED and x["tag"] == tag and KEY.fullmatch(x["budget"]))
                    require(int(x["n"]) == SIZES[tag] and 0 < int(x["count"]) < SIZES[tag])
                    require(abs(float(x["precision"]) * int(x["count"]) - float(x["recovered"])) < 1.e-6)
                    cols = ("tag", "method", "budget", "n", "positive", "count", "precision", "recall", "recovered")
                    cost.append({k: x[k] for k in cols})
                for x in lines(sub / "paired.tsv"):
                    if x["metric"] != "recovered":
                        continue
                    require(x["method"] in ALLOWED and x["base"] in ALLOWED and x["tag"] == tag)
                    require(x["group"] in {"compound", "protein", "cross"} and KEY.fullmatch(x["budget"]))
                    cols = ("tag", "method", "base", "group", "budget", "count", "change", "lo", "hi", "positive")
                    uncertainty.append({k: x[k] for k in cols})
    require(len(fits) == 154 and len(ledger) == 6)
    require(all(x == 4 * len(ALLOWED) for x in Counter((p["study"], p["cohort"]) for p in performance).values()))
    dest.mkdir(parents=True, exist_ok=False)
    for name, data in (("models", fits), ("panels", ledger)):
        (dest / (name + ".json")).write_text(json.dumps(data, indent=2, sort_keys=True) + "\n",
                                              encoding="utf8", newline="\n")
    for name, data in (("comparison", performance), ("effects", effects), ("budget", cost),
                       ("sensitivity", resampled), ("yield", uncertainty)):
        write(dest / (name + ".tsv"), data)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("root", type=Path, help="Private competition output root")
    args.add_argument("destination", type=Path)
    inputs = args.parse_args()
    tables(inputs.root, inputs.destination)
