"""Check a staged private witness fit using invented bit patterns and logits."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from aigis.phase15.witness import Witness, inventory
from aigis.phase15.witness.history import BASE, DISTANCES, default_location


def example(eligible, n=3):
    """Synthetic arrays for interface tests only. No measured or predicted records."""
    rng = np.random.default_rng(602)
    candidates = np.flatnonzero(eligible)[:39]
    fields = dict(
        q=np.repeat(np.arange(n, dtype=np.int32), 39),
        t=np.tile(candidates.astype(np.int16), n),
        source=np.ones(n * 39, np.int16),
        broad=np.tile(candidates[:10], (n, 1)),
        general=np.tile(candidates[2:12], (n, 1)),
        fp=rng.integers(0, 256, (n, 5, 256), dtype=np.uint8),
        article=np.full(n, 0.7, np.float32),
    )
    for key in DISTANCES:
        fields[key] = np.full(n, 0.55, np.float32)
    for key in BASE:
        fields[key] = rng.normal(size=n * 39).astype(np.float32)
    fields["leader"] = np.tile(-np.arange(39, dtype=np.float32), n)
    fields["prior"] = fields["leader"].copy()
    return fields


def check(root, directory=None):
    path = default_location(root) if directory is None else directory
    with (path / "model.json").open(encoding="utf-8") as file:
        spec = json.load(file)
    required = list(inventory(root, directory=path))
    for f in required:
        if not f.is_file():
            raise FileNotFoundError(f.name)
        if f.parent == path and f.name != "model.json":
            with f.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if spec["sha256"][f.name] != actual:
                raise ValueError(f"Unexpected contents in {f.name}")
        print(f.relative_to(root) if f.is_relative_to(root) else f.name)
    predictor = Witness(root, directory=path, device="cpu")
    features = example(predictor.history.eligible)
    batch = predictor.predict_details(features, cohort="23")
    if (
        batch.targets.shape != (3, 10)
        or np.any(np.diff(np.sort(batch.targets, 1), axis=1) == 0)
        or not np.isfinite(batch.scores).all()
    ):
        raise ValueError("Expected ten unique targets with finite logits")
    for i in range(3):
        mask = features["q"] == i
        case = {
            k: (v[mask] if len(v) == len(mask) else v[i : i + 1])
            for k, v in features.items()
        }
        case["q"] = np.zeros_like(case["q"])
        single = predictor.predict_details(case, cohort="23")
        np.testing.assert_array_equal(single.targets, batch.targets[i : i + 1])
        np.testing.assert_allclose(
            single.scores, batch.scores[i : i + 1], rtol=2.0e-5, atol=2.0e-5
        )
    print(
        f"OK: {len(required)} input files. Three single-query CPU predictions agree with batch."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--directory", type=Path)
    args = parser.parse_args()
    check(args.root, args.directory)
