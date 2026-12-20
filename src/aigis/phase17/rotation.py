"""Study-level rotation and out-of-sample molecular prediction design."""

from dataclasses import dataclass
from itertools import product

import numpy as np

ARMS = ("views", "chem", "mol", "ablate")
SEEDS = (6523, 3907, 8521)


@dataclass(frozen=True)
class Allocation:
    """Three disjoint roles on a grouped development panel."""

    fold: int
    seed: int
    arm: str
    diagonal: bool = False

    def __post_init__(self):
        if (
            self.fold not in range(2 if self.diagonal else 4)
            or self.arm not in ARMS
            or self.seed < 0
        ):
            raise ValueError("Invalid fold, arm or seed")

    @property
    def key(self):
        """The four cyclic pairs are 0..3. Indices 4 and 5 close both diagonals."""
        return self.fold + 4 if self.diagonal else self.fold

    @property
    def pair(self):
        return self.fold, (self.fold + (2 if self.diagonal else 1)) % 4

    @property
    def name(self):
        return f"{self.arm}_{self.seed}_f{self.key}"

    @classmethod
    def by_pair(cls, key, seed=SEEDS[0], arm=ARMS[0]):
        if key not in range(6):
            raise ValueError("Choose one of six distinct pairs")
        return cls(key % 4, seed, arm, key >= 4)

    def roles(self, folds):
        """Two blocks for molecular updating, one for the downstream fit and one held."""
        folds = np.asarray(folds)
        if folds.ndim != 1 or not np.array_equal(np.unique(folds), np.arange(4)):
            raise ValueError("Four nonempty groups of folded rows required")
        held = folds == self.fold
        fit = folds == self.pair[1]
        return np.flatnonzero(~(held | fit)), np.flatnonzero(fit), np.flatnonzero(held)

    @classmethod
    def task(cls, index):
        """One-based array. Each group of four is one complete cross-fit."""
        combinations = tuple(product(SEEDS, ARMS, range(4)))
        if 49 <= index <= 72:
            seed, arm, fold = tuple(product(SEEDS, ARMS, range(2)))[index - 49]
            return cls(fold, seed, arm, True)
        if index < 1 or index > len(combinations):
            raise IndexError(
                "Expected a one-based training index in 1..48 or the optional 49..72"
            )
        seed, arm, fold = combinations[index - 1]
        return cls(fold, seed, arm, False)


def check_groups(fold, columns):
    """Each supplied molecular or study identifier must belong to just one fold."""
    if not columns:
        raise ValueError("Group identifiers required")
    for name, values in columns.items():
        values = np.asarray(values)
        if values.ndim != 1 or values.shape != fold.shape:
            raise ValueError(f"Invalid grouping {name}")
        _, i = np.unique(values, return_inverse=True)
        i = i.ravel()
        assigned = np.empty(len(fold), dtype=np.int64)
        assigned[i] = fold
        if not np.array_equal(assigned[i], fold):
            raise ValueError(f"Identifier crosses folds in {name}")


def verify_panel(z, targets):
    """Validate a group-locked developmental transfer panel of packed molecular inputs."""
    folds = z["fold"]
    n = len(folds)
    Allocation.task(1).roles(folds)
    check_groups(folds, {"group": z["group"]})
    records = z["records"]
    if (
        records.ndim != 2
        or records.shape[1] != 4
        or records.dtype.kind not in "iu"
        or not len(records)
    ):
        raise ValueError(
            "Expected integer molecule, endpoint, target and activity columns"
        )
    i, e, t, y = records.T
    if (
        np.any(i[1:] < i[:-1])
        or i.min() < 0
        or i.max() >= n
        or not np.isin(e, [0, 1]).all()
    ):
        raise ValueError("Invalid record order, query or endpoint")
    if t.min() < 0 or t.max() >= targets or not np.isin(y, [0, 1]).all():
        raise ValueError("Invalid target or response")
    key = (i.astype(np.int64) * targets + t) * 2 + e
    if len(np.unique(key)) != len(key):
        raise ValueError("Multiple responses for the same query, endpoint and receptor")
    if z["packed"].dtype != np.uint8 or z["packed"].shape != (n, 5, 256):
        raise ValueError("Expected five packed fingerprints")
    for k, d in [("graph", 2048), ("language", 768)]:
        if z[k].shape != (n, d) or not np.isfinite(z[k]).all():
            raise ValueError(f"Incompatible {k} view")
    if (
        z["eligible"].shape != (targets,)
        or z["eligible"].dtype != bool
        or not z["eligible"][t].all()
    ):
        raise ValueError("Targets outside the eligibility mask")
