"""Recompute cross-fitted scores on the two development sources. No new model fit."""

import argparse
import json
import os
from pathlib import Path
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    os.environ["AIGIS_ROOT"] = str(root)
    from aigis.phase15._stack import development
    from aigis.phase15.prepare import source_prior
    from aigis.phase15.train import training_data
    from aigis.phase15.predictor import stable_ten
    from aigis.phase15.witness.history import default_location
    from threadpoolctl import threadpool_limits

    folder = default_location(root).parent
    with threadpool_limits(args.threads):
        np.testing.assert_array_equal(
            np.load(folder.parent / "log_source_counts.npy"), source_prior(root)
        )
        _, y, _, folds = training_data()
        print(
            json.dumps(
                dict(
                    queries=len(folds),
                    positives=y["y"].nnz,
                    rows_per_fold=np.bincount(folds).tolist(),
                )
            )
        )
        del y
        components, (prior, initial) = development.prepair()
        q, t = components[0]["q"], components[0]["t"]
        leader, front = components[-1]["leader"]
        observed = {
            "leader": leader,
            "front": front,
            "prior": prior,
            "initial": initial,
        }
        del components
        with np.load(folder / "development_anchor.npz", allow_pickle=False) as frozen:
            print("Candidate rows", len(t))
            errors = {}
            for name, values in observed.items():
                expected = frozen[name]
                if values.shape != expected.shape or not np.isfinite(values).all():
                    raise ValueError("Invalid development rows")
                errors[name] = float(np.max(np.abs(expected - values)))
            print(json.dumps(errors))
            for a, b in (("leader", "front"), ("prior", "initial")):
                got = stable_ten(q, t, observed[a], observed[b])[0]
                ref = stable_ten(q, t, frozen[a], frozen[b])[0]
                hit = int(np.all(got == ref, axis=1).sum())
                print(f"{a}: {hit}/{len(ref)} ordered top tens agree")
                np.testing.assert_array_equal(got, ref)


if __name__ == "__main__":
    main()
