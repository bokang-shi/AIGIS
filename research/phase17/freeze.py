"""Freeze the historical candidates needed for a grouped refit on another host."""

import argparse
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from aigis.phase15.molecular.assets import sha256
from aigis.phase15.witness.history import BASE, DISTANCES, TARGETS, Candidates, History


def unpack(path, panel):
    with np.load(panel, allow_pickle=False) as z:
        fp, fold, eligible, records = [
            z[k] for k in ("packed", "fold", "eligible", "records")
        ]
    with np.load(path, allow_pickle=False) as z:
        if str(z["panel"]) != sha256(panel):
            raise ValueError("Invalid development candidate cache")
        f = {
            k: z[k]
            for k in (
                *BASE,
                *DISTANCES,
                "q",
                "t",
                "source",
                "broad",
                "general",
                "article",
                "group",
            )
        }
        f["fp"] = fp
        batch = Candidates.build(f, cohort="23", fold=fold)
        support = z["support"]
        graphs = {
            str(k): csr_matrix(
                tuple(z[str(k) + "_" + v] for v in ("data", "indices", "indptr")),
                shape=(TARGETS, TARGETS),
            )
            for k in z["graphs"]
        }

    def outcome(value):
        x = records[records[:, 3] == value]
        return csr_matrix(
            (np.ones(len(x), "f"), (x[:, 0], x[:, 2])), shape=(len(fold), TARGETS)
        )

    return batch, History.build(
        batch, outcome(1), outcome(0), eligible, support, graphs
    )


def freeze(root, development, destination):
    from research.phase17.historical import original

    batch, h = original(root, development, archive=False)
    data = {
        key: getattr(batch, key)
        for key in ["q", "t", "broad", "general", "article", "group"]
    }
    data.update({k: batch.raw[k] for k in (*BASE, "source")})
    data.update(batch.distance)
    data.update(panel=sha256(development), support=h.support, graphs=list(h.graphs))
    for k, g in h.graphs.items():
        data.update({k + "_" + v: getattr(g, v) for v in ["data", "indices", "indptr"]})
    dst = Path(destination)
    dst.parent.mkdir(parents=True, exist_ok=True)
    want = dst if dst.is_file() else dst.with_suffix(".writing")
    if want != dst:
        with want.open("wb") as stream:
            np.savez_compressed(stream, **data)
    copy, sub = unpack(want, development)
    n = len(batch)
    for key in batch.__dataclass_fields__:
        a, b = getattr(batch, key), getattr(copy, key)
        if isinstance(a, dict):
            for f in a:
                np.testing.assert_array_equal(a[f], b[f])
        else:
            np.testing.assert_array_equal(a, b)
    for field in ("pos", "neg"):
        if (getattr(h, field)[:n] != getattr(sub, field)).nnz:
            raise ValueError("Historical label mismatch")
    for name in h.graphs:
        if (h.graphs[name] != sub.graphs[name]).nnz:
            raise ValueError("Historical graph mismatch")
    if want != dst:
        want.rename(dst)
    return sha256(dst)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ["assets", "development", "out"]:
        p.add_argument("--" + arg, required=True, type=Path)
    a = p.parse_args()
    print(freeze(a.assets, a.development, a.out))
