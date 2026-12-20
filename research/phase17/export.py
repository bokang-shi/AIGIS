"""Export a private prediction index for one complete outer model. No asset is duplicated."""

import argparse
import json
import os
from pathlib import Path

from aigis.phase15.molecular.assets import sha256
from aigis.phase17.calibration import recipe
from research.phase17.historical import original, partition
from research.phase17.nested import files


def export(assets, panel, sources, weights, folder, *, policy="independent"):
    """Export the donor subset, exactly one set of fitted heads and pointers to existing weights."""
    recipe(policy)
    dest = Path(folder)
    weights = Path(weights)
    train = json.loads((weights / "settings.json").read_text(encoding="utf8"))
    index = weights / "columns.json"
    specification = json.loads(index.read_text(encoding="utf8"))
    k = train["fold"] + 6
    expected = train["inputs"][str(k)]
    if expected["panel"] != sha256(panel):
        raise ValueError("The development panel changed")
    dest.mkdir(parents=True, exist_ok=True)

    def resource(path):
        return {
            "file": Path(os.path.relpath(path, dest)).as_posix(),
            "sha256": sha256(path),
        }

    batch, h = original(assets, panel)
    history, _, ref, _query, _ = partition(batch, h, k)
    hist = dest / "donors.npz"
    if hist.exists():
        import numpy as np

        from aigis.phase15.witness.history import History

        stored = History.load(hist)
        for key in history.__dataclass_fields__:
            if key == "graphs":
                if any((x != stored.graphs[g]).nnz for g, x in history.graphs.items()):
                    raise ValueError("Different protein graphs")
            elif key in ("pos", "neg"):
                if (getattr(history, key) != getattr(stored, key)).nnz:
                    raise ValueError("Different donor records")
            elif not np.array_equal(getattr(history, key), getattr(stored, key)):
                raise ValueError("Different history at " + key)
    else:
        tmp = hist.with_suffix(".tmp")
        history.save(tmp)
        tmp.rename(hist)
    fit = json.loads(Path(sources).read_text(encoding="utf8"))
    inputs = {
        key: [dict(pair=j, **resource(f)) for j, f in family]
        for key, family in files(fit, k).items()
    }
    if {k: [f["sha256"] for f in group] for k, group in inputs.items()} != expected[
        "files"
    ]:
        raise ValueError(
            "The fitted molecular ensemble differs from the training records"
        )
    heads = [
        dict(head=name, **resource(weights / (name + ".lgb")))
        for name in specification["heads"]
    ]
    metadata = {
        "version": 1,
        "n_donors": len(ref),
        "excluded": k - 6,
        "policy": policy,
        "history": resource(hist),
        "models": inputs,
        "learner": resource(index),
        "heads": heads,
    }
    if "descriptors" in fit:
        protein = resource(fit["descriptors"])
        protein["key"] = fit.get("key", "global_mean")
        if {k: protein[k] for k in ("sha256", "key")} != expected.get("protein"):
            raise ValueError("Protein references differ from fitting")
        metadata["protein"] = protein
    elif "protein" in expected:
        raise ValueError("Missing receptor descriptor file")
    path = dest / f"{policy}.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf8")) != metadata:
            raise FileExistsError("Existing model has different parameters")
    else:
        with path.open("x", encoding="utf8") as f:
            json.dump(metadata, f, indent=2)
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["assets", "panel", "sources", "weights", "folder"]:
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--policy", default="independent")
    print(export(**vars(p.parse_args())))
